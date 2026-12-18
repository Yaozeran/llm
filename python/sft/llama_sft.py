import torch
from torch import nn
from torch.nn import functional as F

from download_model import BASE_MODELS


class LlamaEncoding:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.eot_token = tokenizer.eos_token_id

    def encode_ordinary(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def encode_prompt(self, text):
        return [self.tokenizer.bos_token_id, *self.encode_ordinary(text)]

    def decode(self, tokens):
        return self.tokenizer.decode(tokens)


class LlamaSFT(nn.Module):
    def __init__(self, model, device, eos_token_id):
        super().__init__()
        self.model = model
        self.device = device
        self.eos_token_id = eos_token_id
        self.context_length = model.config.max_position_embeddings

    def forward(self, inputs, targets):
        targets = targets.to(self.device)
        logits = self.model(input_ids=inputs.to(self.device), use_cache=False).logits
        supervised = targets != -1
        loss = F.cross_entropy(logits[supervised].float(), targets[supervised])
        return None, loss

    @torch.inference_mode()
    def generate(self, inputs, max_new_tokens, temperature=1.0, top_k=1):
        inputs = inputs.to(self.device)
        sampling = {} if top_k == 1 else {"temperature": temperature, "top_k": top_k}
        return self.model.generate(
            inputs,
            attention_mask=torch.ones_like(inputs),
            max_length=inputs.size(1) + max_new_tokens,
            do_sample=top_k != 1,
            eos_token_id=self.eos_token_id,
            pad_token_id=self.eos_token_id,
            **sampling,
        )

    def save_adapter(self, path):
        self.model.save_pretrained(path)


def load_llama(model_name, *, adapter_path=None):
    model_id, model_dir = BASE_MODELS[model_name]
    if not (model_dir / "config.json").is_file() or not any(model_dir.glob("*.safetensors")):
        raise SystemExit(
            f"Missing {model_id} weights in {model_dir}. "
            f"Run sft/download_model.py --model {model_name} first."
        )
    try:
        from peft import LoraConfig, PeftModel, TaskType, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as error:
        raise SystemExit(f"Install the SFT dependencies from requirements.txt: {error}") from None

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.float16, local_files_only=True
    )
    if adapter_path is None:
        base.activation_checkpointing_enable()
        model = get_peft_model(
            base,
            LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=8,
                lora_alpha=16,
                target_modules=["q_proj", "v_proj"],
            ),
        )
        print(f"Training {model_id} LoRA adapters on {device}", flush=True)
    else:
        model = PeftModel.from_pretrained(base, adapter_path, local_files_only=True).eval()
    return LlamaSFT(model.to(device), device, tokenizer.eos_token_id), LlamaEncoding(tokenizer)
