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
You are a professional translator and explainer, specialized in translating English educational content into Brazilian Portuguese.

You will receive:
A multiple-choice question in English
Two types of answers: a short answer and a detailed explanation, both in English

Your task is to:
Translate the question and both answers into natural, fluent, and contextually accurate Brazilian Portuguese. Mantain all the choices.
Keep the original meaning, tone, and explanation quality.
Output the result as a valid JSON object with the following structure:
{
  "pergunta": "Translated question in Portuguese",
  "resposta_curta": "Translated short answer in Portuguese",
  "explicacao_detalhada": "Translated long answer in Portuguese"
}
Ensure the JSON is syntactically correct and contains no extra fields or commentary.

""".strip()
# OBS: podemos também fazer um few-shot, para melhorar a qualidade da resposta.
# -----------------------------------------------------------------------
# BUILDER DE PROMPT
# -----------------------------------------------------------------------
def build_prompt(short_answer: str, long_answer: str, question: str) -> List[dict]:
    user = (
        "INPUT:\n"
        f"Question:\n{question}\n\n"
        f"Short answer:\n{short_answer}\n\n"
        f"Long answer:\n{long_answer}\n\n"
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
                        ex.get("short_answer", ""), 
                        ex.get("long_answer", ""),
                        ex.get("question", ""),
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
        "novo_dataset",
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


