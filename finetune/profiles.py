"""Explicit checkpoint support, independently of quality or GPU qualification."""
import copy

ATTENTION = ["q_proj", "k_proj", "v_proj", "o_proj"]
DENSE = ATTENTION + ["gate_proj", "up_proj", "down_proj"]
MODERN = "modern"
PROFILES = {
    "nanbeige-3b": dict(repo="Nanbeige/Nanbeige4.2-3B", revision="b82e54bd609793562a75cbf9337970a93369eab5",
                        architecture="NanbeigeForCausalLM", backend="nanbeige", runtime="nanbeige",
                        context=16384, dtype="float16", learning_rate=5e-5, targets=DENSE,
                        header="<|im_start|>assistant\n", template_options=dict(enable_thinking=False, preserve_thinking=False, tool_call_format="xml"),
                        min_vram_gib=16, export_ram_gib=16, export_disk_gib=30,
                        trust_remote_code=True, tool_parser="nanbeige native XML"),
    "north-mini-code": dict(repo="CohereLabs/North-Mini-Code-1.0", revision="d11e61a842617a22dc328552fa5bb86231ee4f37",
                            architecture="Cohere2MoeForCausalLM", backend="north", runtime=MODERN,
                            context=16384, dtype="bfloat16", learning_rate=1e-5, targets=ATTENTION,
                            header="<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>",
                            template_options=dict(reasoning=True, regen_tool_call_ids=True), min_vram_gib=75,
                            export_ram_gib=110, export_disk_gib=210, trust_remote_code=False,
                            tool_parser="Cohere native action format"),
    "qwen3-4b": dict(repo="Qwen/Qwen3-4B", revision="1cfa9a7208912126459214e8b04321603b3df60c",
                     architecture="Qwen3ForCausalLM", backend="dense", runtime=MODERN,
                     context=8192, dtype="bfloat16", learning_rate=5e-5, targets=DENSE,
                     header="<|im_start|>assistant\n", template_options=dict(enable_thinking=False),
                     min_vram_gib=12, export_ram_gib=20, export_disk_gib=35, trust_remote_code=False, tool_parser="Qwen native tool_call"),
    "qwen3-8b": dict(repo="Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218",
                     architecture="Qwen3ForCausalLM", backend="dense", runtime=MODERN,
                     context=8192, dtype="bfloat16", learning_rate=5e-5, targets=DENSE,
                     header="<|im_start|>assistant\n", template_options=dict(enable_thinking=False),
                     min_vram_gib=16, export_ram_gib=32, export_disk_gib=60, trust_remote_code=False, tool_parser="Qwen native tool_call"),
    "llama31-8b": dict(repo="meta-llama/Llama-3.1-8B-Instruct", revision="0e9e39f249a16976918f6564b8830bc894c89659",
                       architecture="LlamaForCausalLM", backend="dense", runtime=MODERN,
                       context=8192, dtype="bfloat16", learning_rate=5e-5, targets=DENSE,
                       header="<|start_header_id|>assistant<|end_header_id|>\n\n", template_options={},
                       min_vram_gib=16, export_ram_gib=32, export_disk_gib=60, trust_remote_code=False,
                       tool_parser="Llama 3.1 native JSON", gated_access=True),
}


def profile(name):
    if not isinstance(name, str) or name not in PROFILES:
        raise ValueError(f"Unsupported profile {name!r}; choose {', '.join(PROFILES)}. New architectures require an adapter and qualification.")
    return dict(copy.deepcopy(PROFILES[name]), name=name, qualification="experimental; GPU qualification pending")
