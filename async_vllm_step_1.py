# SPDX-License-Identifier: Apache-2.0
# © 2025 Walcy – Sintetizador de reasoning melhorado em PT-BR com processamento em batch


import json
import asyncio
from itertools import islice
from typing import List, Tuple

from pydantic import BaseModel
from datasets import load_dataset
from openai import AsyncOpenAI, BadRequestError


# -----------------------------------------------------------------------
# CLIENTE ASSÍNCRONO vLLM
# -----------------------------------------------------------------------
client = AsyncOpenAI(
    base_url="http://localhost:8000/v1",
    api_key="no-key-needed"
)

# -----------------------------------------------------------------------
# ESQUEMA SINTÉTICO
# -----------------------------------------------------------------------
class AmostraMatematicaPT(BaseModel):
    pergunta_traduzida: str       # Pergunta traduzida para português brasileiro
    raciocinio_melhorado: str    # Explicação passo-a-passo em português
    resposta_final: str           # Resposta final concisa

JSON_SCHEMA = AmostraMatematicaPT.model_json_schema()

# -----------------------------------------------------------------------
# PARÂMETROS
# -----------------------------------------------------------------------
BATCH_SIZE = 32  # Ajuste conforme throughput da GPU
OUTPUT_FILE = "result_step_1.jsonl"

# -----------------------------------------------------------------------
# PROMPT PADRÃO
# -----------------------------------------------------------------------
SYSTEM_PROMPT = """
You are given a detailed answer trace that includes internal reasoning and a final selected answer (e.g., a letter or conclusion).
Based on that trace, generate two structured responses in JSON format:

1. **"short_answer"**: State the final answer clearly. Then briefly justify it using only the most relevant reasoning found in the trace. The justification should be concise but logically sound.
2. **"long_answer"**: Provide a fluent, complete summary of the full reasoning that led to the final answer. Preserve the logical structure, address the elimination of incorrect options shortly if present, and ensure the explanation reads smoothly and professionally. End with: **Final answer: C** (or whatever letter/response was selected), without using boxed notation.

Respond in valid JSON with the following structure:
{
  "short_answer": "...",
  "long_answer": "..."
}
""".strip()
# OBS: podemos também fazer um few-shot, para melhorar a qualidade da resposta.
# -----------------------------------------------------------------------
# BUILDER DE PROMPT
# -----------------------------------------------------------------------
def build_prompt(original: str) -> List[dict]:
    user = (
        f"Answer trace:\n{original}\n\n"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user}
    ]

# -----------------------------------------------------------------------
# CHAMADA vLLM COM GUIDED_JSON
# -----------------------------------------------------------------------
async def call_vllm(messages, model_id: str):
    try:
        resp = await client.chat.completions.create(
            model=model_id,
            messages=messages,
            temperature=0.0,
            extra_body={
                "guided_json": JSON_SCHEMA,
                "chat_template_kwargs": {"enable_thinking": False}
            }
        )
        msg = resp.choices[0].message
        print(msg)
        raw = msg.content or getattr(msg, "reasoning_content", None)
        # O retorno aqui já é um objeto AmostraMatematicaPT, parseado do JSON
        return AmostraMatematicaPT(**json.loads(raw)) 
    except (BadRequestError, Exception) as e:
        print("Erro vLLM:", e)
        return None


# -----------------------------------------------------------------------
# AUXILIAR PARA PROCESSAR UM BATCH
# -----------------------------------------------------------------------
async def process_batch(batch: List[Tuple[int, dict]], model_id: str):
    prompts = [build_prompt(
                        ex.get("output", ""), # Pegando a resposta original
                        )
                for _, ex in batch]
    tasks = [call_vllm(msgs, model_id) for msgs in prompts]
    results = await asyncio.gather(*tasks) # Renomeado 'raws' para 'results' para maior clareza

    out = []
    for (idx, _), result in zip(batch, results): # Iterando sobre 'results'
        if not result: # 'result' já é um objeto AmostraMatematicaPT ou None
            continue
        try:
            # Não precisamos mais de json.loads(raw) aqui, pois 'result' já é o objeto
            data = result.model_dump() # Convertendo o Pydantic model para um dicionário Python
            data['id'] = idx
            out.append(data)
        except Exception as e: # Capturando exceções genéricas se houver algum problema inesperado
            print(f"Falha ao processar dados do id {idx}: {e}")
    return out

# -----------------------------------------------------------------------
# FLUXO PRINCIPAL
# -----------------------------------------------------------------------
async def main():
    # Carrega dataset em streaming (determinístico sem shuffle):
    ds_stream = load_dataset(
        "nvidia/OpenScience",
        "OS-Q3-235B-4",
        split="train",
        streaming=True
    )

    model_id = (await client.models.list()).data[0].id
    print(model_id)
    buffer = []

    with open(OUTPUT_FILE, "a", encoding="utf-8") as fout:
        for idx, ex in enumerate(ds_stream):
            buffer.append((idx, ex))
            # Quando encher um batch, processa
            if len(buffer) >= BATCH_SIZE:
                
                resultados = await process_batch(buffer, model_id)
                print("+1")
                for res in resultados:
                    fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                buffer = []
        # Processa o restante
        if buffer:
            resultados = await process_batch(buffer, model_id)
            for res in resultados:
                fout.write(json.dumps(res, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    asyncio.run(main())


# É INTERESSANTE TER UM ID PARA CADA INPUT, OU PODEMOS ADICIONAR A PERGUNTA ORIGINAL?
# É NECESSÁRIO SALVAR EM UM DATASET.