"""
AcademicLLMEngine — dual-backend LLM inference with unified interface.

  Backend "api": OpenAI-compatible API (DeepSeek by default). No GPU needed.
  Backend "hf":  Local HuggingFace model (legacy). Requires GPU.

  Interface preserved for main.py:
    Phase 1: load_model(max_new_tokens=1536) → generate plan → unload_model()
    Phase 2: load_model(max_new_tokens=428)  → section writing → unload_model()
"""

import config
import re


class AcademicLLMEngine:
    def __init__(self):
        self.params = config.LLM_PARAMS
        self.backend = config.LLM_BACKEND
        self.model = None
        self.tokenizer = None
        self.llm = None

    # ── Public API ────────────────────────────────────────────

    def load_model(self, max_new_tokens: int = None):
        """Load/init model. API backend is stateless; HF backend loads to GPU."""
        if max_new_tokens is None:
            max_new_tokens = self.params.get("max_new_tokens", 512)
        if self.backend == "api":
            self._init_api(max_new_tokens)
        else:
            self._load_hf(max_new_tokens)

    def unload_model(self):
        """Release resources. API backend is a no-op; HF backend clears GPU memory."""
        if self.backend == "hf" and self.model is not None:
            print("--- [LLM] Unloading model from GPU ...")
            del self.llm
            del self.tokenizer
            del self.model
            self.llm = None
            self.tokenizer = None
            self.model = None
            import torch
            torch.cuda.empty_cache()
            print("--- [LLM] Model unloaded, GPU cache cleared.")
        elif self.backend == "api":
            self.llm = None

    # ── API backend (OpenAI-compatible: DeepSeek / OpenAI / etc.) ──

    def _init_api(self, max_new_tokens: int):
        from langchain_openai import ChatOpenAI

        api_key = config.API_KEY
        if not api_key or api_key == "Your key":
            raise RuntimeError(
                "Set DEEPSEEK_API_KEY before using the API backend."
            )

        if config.API_BASE_URL == "Your API base URL":
            raise ValueError("Set API_BASE_URL to the provider endpoint.")

        print(f"--- [LLM] Using API backend: {config.API_MODEL_NAME} "
              f"@ {config.API_BASE_URL} (max_tokens={max_new_tokens})")

        self.llm = ChatOpenAI(
            model=config.API_MODEL_NAME,
            api_key=api_key,
            base_url=config.API_BASE_URL,
            temperature=self.params["temperature"],
            top_p=self.params["top_p"],
            frequency_penalty=self.params.get("frequency_penalty", 0.0),
            max_tokens=max_new_tokens,
        )

    # ── HF backend (local HuggingFace model) ──────────────────

    def _load_hf(self, max_new_tokens: int):
        import torch
        from transformers import AutoTokenizer, pipeline
        from langchain_huggingface import HuggingFacePipeline

        model_path = config.HF_MODEL_PATH
        print(f"--- [LLM] Loading HF model from {model_path} (max_new_tokens={max_new_tokens}) ...")

        from transformers import AutoModelForCausalLM
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        ).eval()

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.tokenizer.padding_side = "left"

        if hasattr(self.model, "generation_config") and self.model.generation_config.max_length is not None:
            self.model.generation_config.max_length = None

        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": self.params["temperature"] > 0,
            "repetition_penalty": self.params.get("repetition_penalty", 1.15),
        }
        if gen_kwargs["do_sample"]:
            gen_kwargs.update(temperature=self.params["temperature"], top_p=self.params["top_p"])
        pipe = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            return_full_text=False,
            **gen_kwargs,
        )
        self.llm = HuggingFacePipeline(pipeline=pipe)
        print("--- [LLM] Model loaded successfully.")

    # ── Chain construction ─────────────────────────────────────

    def build_chain(self, system_prompt: str, user_prompt_template: str, stop_words=None):
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.output_parsers import StrOutputParser

        if stop_words is None:
            stop_words = ["###", "Note:", "Manuscript:", "Raw Data:"]

        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", user_prompt_template),
        ])

        return prompt | self.llm.bind(stop=stop_words) | StrOutputParser()

    def invoke(self, chain, inputs: dict) -> str:
        return chain.invoke(inputs)

    # ── Output cleaning ────────────────────────────────────────

    @staticmethod
    def _trim_to_last_sentence(text: str) -> str:
        """Trim to last complete sentence boundary."""
        text = text.rstrip()
        if not text:
            return text

        boundaries = [m.end() for m in re.finditer(r'[.!?](?=\s|\n|$)', text)]
        if not boundaries:
            return text

        last = boundaries[-1]
        if last < len(text):
            return text[:last]
        return text

    def clean_output(self, text):

        text = text.strip()

        # Strip dialogue labels echoed by the model.
        dialogue_starters = ['Human:', 'Assistant:', 'AI:', 'Bot:', 'System:', 'User:']
        for starter in dialogue_starters:
            if text.startswith(starter):
                # Prefer the explicit answer when present.
                answer_match = re.search(r'(?:^|\n)Answer:\s*', text)
                if answer_match:
                    text = text[answer_match.end():].strip()
                else:
                    text = text[len(starter):].strip()
                    for s2 in dialogue_starters:
                        if text.startswith(s2):
                            text = text[len(s2):].strip()
                break

        for starter in dialogue_starters:
            if starter in text:
                parts = text.rsplit(starter, 1)
                text = parts[-1].strip()

        text = re.sub(r'^#{1,6}\s.*$', '', text, flags=re.MULTILINE).strip()
        text = re.sub(r'^\*{1,6}\s.*$', '', text, flags=re.MULTILINE).strip()
        text = text.strip()

        # Skip a standalone heading before the prose.
        if '\n\n' in text:
            first_line = text.split('\n\n')[0].strip()
            rest = text.split('\n\n', 1)[1].strip()
            if len(first_line) < 60 and not any(p in first_line for p in ('.', '?', '!', ':', ';')):
                text = rest
        else:
            first_line = text.strip()
            if len(first_line) < 60 and not any(p in first_line for p in ('.', '?', '!', ':', ';')):
                text = ''

        text = text.split('\n\n')[0].strip()

        stop_words = ["###", "Word count:", "**Note:**", "End of output", "We are given",
                      "Key points from the raw data:", "We are now ready to", "- TERMINOLOGY:",
                      "Manuscript text:",
                      "- NO META-TALK:", "- FIDELITY:", "Please write", "Please revise", "Write the",
                      "Please check", "Please", "The next step","No errors","The assumptions","The residuals",
                      ".  ","The files were"]
        for word in stop_words:
            if word in text:
                text = text.split(word)[0].strip()

        text = AcademicLLMEngine._trim_to_last_sentence(text)

        return text.strip()

    @staticmethod
    def clean_plan_output(text: str) -> str:
        """Minimal cleanup for Narrative Plan — preserves headings and multi-paragraph structure."""
        text = text.strip()

        dialogue_starters = ['Human:', 'Assistant:', 'AI:', 'Bot:', 'System:', 'User:']
        for starter in dialogue_starters:
            if text.startswith(starter):
                text = text[len(starter):].strip()
                for s2 in dialogue_starters:
                    if text.startswith(s2):
                        text = text[len(s2):].strip()
                break
        for starter in dialogue_starters:
            if starter in text:
                parts = text.rsplit(starter, 1)
                text = parts[-1].strip()

        meta_prefixes = [
            "Here is the Narrative Plan",
            "Here is the narrative plan",
            "Narrative Plan:",
            "Below is the",
            "Here is the",
        ]
        for prefix in meta_prefixes:
            if text.startswith(prefix):
                text = text[len(prefix):].strip()
                if text.startswith(":"):
                    text = text[1:].strip()
                break

        section_markers = [
            "1. RESEARCH QUESTION",
            "1. Research Question",
            "1. research question",
        ]
        for marker in section_markers:
            first = text.find(marker)
            if first != -1:
                second = text.find(marker, first + len(marker))
                if second != -1:
                    text = text[:second].strip()
                    break

        stop_words = ["###", "End of output", "Note:", "We are given",
                      "Please write", "Please revise", "Please check", "Please"]
        for word in stop_words:
            if word in text:
                text = text.split(word)[0].strip()

        text = AcademicLLMEngine._trim_to_last_sentence(text)

        return text.strip()
