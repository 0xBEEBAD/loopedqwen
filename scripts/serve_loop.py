"""Serve a stock or fixed-depth Qwen3.8 arm via the local mlx-lm chat API."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import LRUPromptCache
from mlx_lm.server import APIHandler, ResponseGenerator, _run_http_server

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from looped_qwen38 import LoopConfig, LoopedQwen38


class ServedLoop(LoopedQwen38):
    def make_cache(self):
        return self.make_loop_cache()


class FixedModel:
    is_batchable = False
    draft_model = None

    def __init__(self, args):
        self.cli_args = args
        self.model_key = (str(args.model), str(args.checkpoint) if args.depth else None, args.depth)
        self.modes = (
            {f"qwen38-t{args.depth}-off": False}
            if args.depth
            else {"qwen38-base-off": False, "qwen38-base-xhigh": True}
        )
        self.default_id = next(iter(self.modes))
        config = json.loads((args.model / "config.json").read_text())
        self.context = min(args.context, config["text_config"]["max_position_embeddings"])
        model, self.tokenizer = load(str(args.model))
        if args.depth:
            metadata = json.loads(args.checkpoint.with_suffix(".json").read_text())
            if args.depth > metadata["T_max"]:
                raise ValueError(f"checkpoint trained only through T={metadata['T_max']}")
            cfg = replace(LoopConfig(**metadata["loop_config"]), num_passes=args.depth)
            model = ServedLoop(model, cfg)
            model.load_adapters(str(args.checkpoint))
        model.eval()
        self.model = model

    def load_default(self):
        self.load(self.default_id)

    def load(self, model_path, adapter_path=None, draft_model_path=None):
        if model_path not in self.modes:
            raise ValueError(f"unknown model {model_path!r}; available: {', '.join(self.modes)}")
        if adapter_path is not None or draft_model_path not in (None, "default_model"):
            raise ValueError("the model's checkpoint and decoding configuration are fixed")
        return self.model, self.tokenizer


class FixedResponseGenerator(ResponseGenerator):
    def _tokenize(self, tokenizer, request, args):
        on = self.model_provider.modes[args.model.model]
        args.chat_template_kwargs = {"enable_thinking": on, "reasoning_effort": "xhigh"}
        result = super()._tokenize(tokenizer, request, args)
        remaining = self.model_provider.context - len(result[0])
        if remaining <= 0:
            raise ValueError(f"prompt exceeds the served context ({self.model_provider.context} tokens)")
        args.max_tokens = min(args.max_tokens, remaining)
        return result


class BenchmarkAPI(APIHandler):
    def send_json(self, data, status=200):
        body = json.dumps(data).encode()
        self._set_completion_headers(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def handle_models_request(self):
        provider = self.response_generator.model_provider
        self.send_json({"object": "list", "data": [
            {"id": name, "object": "model", "owned_by": "local", "max_model_len": provider.context}
            for name in provider.modes
        ]})

    def do_POST(self):
        if self.path not in {"/detokenize", "/v1/detokenize"}:
            return super().do_POST()
        provider = self.response_generator.model_provider
        try:
            size = int(self.headers["Content-Length"])
            if not 0 < size <= 4_000_000:
                raise ValueError("invalid request size")
            body = json.loads(self.rfile.read(size))
            provider.load(body.get("model", provider.default_id))
            tokens = body["tokens"]
            if not isinstance(tokens, list) or any(type(token) is not int for token in tokens):
                raise ValueError("tokens must be an array of integers")
            text = provider.tokenizer.decode(tokens, skip_special_tokens=False)
        except (AttributeError, KeyError, OverflowError, TypeError, ValueError) as exc:
            self.send_json({"error": str(exc)}, 400)
            return
        self.send_json({"prompt": text})

    def handle_completion(self, request, stop_words):
        provider = self.response_generator.model_provider
        if self.requested_model not in provider.modes:
            self.send_json({"error": f"unknown model {self.requested_model!r}"}, 404)
            return
        if self.max_tokens <= 0:
            self.send_json({"error": "max_tokens must be positive"}, 400)
            return
        choice = self.body.get("tool_choice", "auto")
        if choice == "none":
            request.tools = None
        elif choice not in (None, "auto"):
            self.send_json({"error": "only auto and none tool choice are supported"}, 400)
            return
        return super().handle_completion(request, stop_words)

    def generate_response(self, *args, **kwargs):
        response = super().generate_response(*args, **kwargs)
        choice = response["choices"][0]
        message = choice.get("message", choice.get("delta"))
        if message is not None:
            if "reasoning" in message:
                message["reasoning_content"] = message.pop("reasoning")
            if not self.stream:
                message.setdefault("content", None)
                if choice["finish_reason"] == "tool_calls" and not message.get("tool_calls"):
                    choice["finish_reason"] = "stop"
        if self.body.get("return_token_ids") and kwargs.get("tokens") is not None:
            choice["token_ids"] = kwargs["tokens"]
        return response


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "models/Qwen3.8-27B-8bit")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "runs/gate4_cotret/ckpt_300.safetensors")
    parser.add_argument("--depth", type=int, choices=range(5), default=0, help="0 serves stock Qwen")
    parser.add_argument("--port", type=int, default=9128)
    parser.add_argument("--context", type=int, default=32768)
    parser.add_argument("--max-tokens", type=int, default=1536, help="default when the client supplies no cap")
    args = parser.parse_args()
    if args.context < 2 or args.max_tokens <= 0:
        parser.error("--context must exceed 1 and --max-tokens must be positive")
    args.chat_template_args = {}
    args.allowed_origins = ()
    args.temp = 0.0
    args.top_p = 1.0
    args.top_k = 0
    args.min_p = 0.0
    args.prefill_step_size = 512
    args.num_draft_tokens = 0
    args.prompt_cache_bytes = None
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    mx.set_memory_limit(85_000_000_000)
    mx.set_cache_limit(2_000_000_000)
    provider = FixedModel(args)
    generator = FixedResponseGenerator(provider, LRUPromptCache(max_size=0))
    _run_http_server("127.0.0.1", args.port, generator, handler_class=BenchmarkAPI)


if __name__ == "__main__":
    main()
