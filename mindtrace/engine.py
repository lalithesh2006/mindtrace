import os
import warnings
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .metrics import clean_token

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

DEFAULT_MODEL_ID = "Qwen/Qwen3-0.6B"


class MindTraceEngine:
    def __init__(self, model_id: str = DEFAULT_MODEL_ID, device: str | None = None):
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype=self.dtype,
            attn_implementation="eager",
            low_cpu_mem_usage=True,
        )
        self.model.to(self.device)
        self.model.eval()
        self.num_layers = int(self.model.config.num_hidden_layers)
        self.num_heads = int(self.model.config.num_attention_heads)

    def decode_token(self, token_id: int) -> str:
        value = self.tokenizer.decode([int(token_id)], clean_up_tokenization_spaces=False)
        value = value.replace("\n", "\u21b5").replace("\t", "\u21e5")
        return value if value.strip() else "\u2420"

    def run_inference(self, text: str, deep: bool = True, max_length: int = 40) -> dict[str, Any]:
        if not text.strip():
            raise ValueError("Enter a sentence first.")
        encoded = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}

        with torch.inference_mode():
            output = self.model(
                **encoded,
                output_attentions=deep,
                output_hidden_states=deep,
                use_cache=False,
                return_dict=True,
            )

        next_probs = torch.softmax(output.logits[0, -1].float(), dim=-1).cpu().numpy()
        token_ids = encoded["input_ids"][0].cpu().tolist()
        raw_tokens = self.tokenizer.convert_ids_to_tokens(token_ids)
        labels = [f"{i}: {clean_token(token)}" for i, token in enumerate(raw_tokens)]

        result: dict[str, Any] = {
            "text": text,
            "token_ids": token_ids,
            "raw_tokens": raw_tokens,
            "labels": labels,
            "probabilities": next_probs,
        }

        if deep:
            if output.attentions is None or output.hidden_states is None:
                raise RuntimeError("The model did not return attention or hidden-state tensors.")
            result["attention"] = [
                layer[0].detach().float().cpu().numpy() for layer in output.attentions
            ]
            result["hidden"] = [
                layer[0].detach().float().cpu().numpy() for layer in output.hidden_states
            ]

        return result

    def generate_continuation(
        self,
        text: str,
        max_length: int = 40,
        max_new_tokens: int = 36,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repetition_penalty: float = 1.05,
    ) -> str:
        encoded = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}

        with torch.inference_mode():
            generated = self.model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        prompt_length = encoded["input_ids"].shape[1]
        return self.tokenizer.decode(generated[0][prompt_length:], skip_special_tokens=True)
