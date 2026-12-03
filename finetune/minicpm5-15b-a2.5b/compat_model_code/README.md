# MiniCPM5-15B-A2.5B compatibility model code

Native `minicpm5_moe` support needs a recent Transformers release, but most fine-tuning frameworks pin an older one. These files let those versions load MiniCPM5-15B-A2.5B through `trust_remote_code=True`.

| File | Purpose |
| --- | --- |
| `modeling_minicpm.py` | Model implementation, compatible with `transformers>=4.57` |
| `configuration_minicpm.py` | Model configuration class |
| `config.json` | The checkpoint configuration plus `auto_map`, which points Transformers to the two files above |

Copy them into a local checkpoint directory before fine-tuning. This works for MiniCPM5-15B-A2.5B, -Base, -SFT and -Midtrain, which share the same `config.json`:

```bash
cp finetune/minicpm5-15b-a2.5b/compat_model_code/{config.json,configuration_minicpm.py,modeling_minicpm.py} \
    /path/to/MiniCPM5-15B-A2.5B/
```

Then load the checkpoint with `trust_remote_code=True` (or `trust_remote_code: true` in a YAML config).

A checkpoint exported after fine-tuning keeps these files. vLLM, SGLang and llama.cpp ignore them. With a recent Transformers, load without `trust_remote_code` to use the native implementation.
