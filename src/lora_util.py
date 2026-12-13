"""LoRA setup shared by SFT and GRPO, with a hard check of the 1M trainable-parameter cap."""
from common import CAP


def add_lora(model, targets, rank, alpha, init_adapter=None):
    from peft import LoraConfig, PeftModel, get_peft_model
    if init_adapter:  # continue training an existing adapter (e.g. GRPO after the SFT warm start)
        model = PeftModel.from_pretrained(model, init_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', r=rank, lora_alpha=alpha,
                                                 target_modules=targets.split(','), lora_dropout=0.0, bias='none'))
    for p in model.parameters():  # FP32 adapter weights: needed for stable FP16 gradient scaling on T4
        if p.requires_grad:
            p.data = p.data.float()
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f'Trainable parameters: {n:,} of {total:,} ({100 * n / total:.3f}%)', flush=True)
    assert 0 < n <= CAP, f'{n} trainable parameters is over the {CAP:,} cap'
    return model, n
