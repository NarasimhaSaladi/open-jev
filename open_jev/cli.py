"""Command-line entry point: ``python -m open_jev {train,eval,predict} ...``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="open-jev")
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="train adapters + head from a YAML config")
    train.add_argument("config")
    train.add_argument("--name", help="run name (default: config file name)")
    train.add_argument("--init-from", help="checkpoint folder to initialise adapter + head weights from")
    train.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                       help="override config values, e.g. --set optim.epochs=2 data.batch_size=8")
    train.add_argument("--device")

    evaluate = commands.add_parser("eval", help="evaluate a checkpoint on a dataset split")
    evaluate.add_argument("checkpoint", help="checkpoint folder or Hugging Face repo id (user/repo)")
    evaluate.add_argument("--split", default="test")
    evaluate.add_argument("--max-questions", type=int, default=1000)
    evaluate.add_argument("--batch-size", type=int, default=16)
    evaluate.add_argument("--num-workers", type=int, default=0)
    evaluate.add_argument("--device")

    predict = commands.add_parser("predict", help="answer one question")
    predict.add_argument("checkpoint", help="checkpoint folder or Hugging Face repo id (user/repo)")
    predict.add_argument("--state", required=True, help="the input text (or @path/to/file.txt)")
    predict.add_argument("--question", required=True, help="question JSON (or @path/to/question.json)")
    predict.add_argument("--device")

    args = parser.parse_args(argv)
    if args.command == "train":
        from .config import Config
        from .trainer import train as run_training

        config = Config.from_yaml(args.config, args.set)
        run_training(config, args.name or Path(args.config).stem, args.init_from, args.device)

    elif args.command == "eval":
        from transformers import AutoTokenizer

        from .checkpoint import load_checkpoint
        from .data import QuestionDataset, load_questions
        from .engine import evaluate as run_eval
        from .engine import make_loader, make_packer, pick_device

        device = pick_device(args.device)
        model, config, _ = load_checkpoint(args.checkpoint, device)
        tokenizer = AutoTokenizer.from_pretrained(config.model.name)
        questions = load_questions(config.data.dataset, args.split, args.max_questions, config.seed)
        dataset = QuestionDataset(questions, make_packer(config, tokenizer))
        loader = make_loader(dataset, config, tokenizer.pad_token_id, shuffle=False, device=device,
                             batch_size=args.batch_size, num_workers=args.num_workers)
        print(json.dumps(run_eval(model, loader, device), indent=2))

    elif args.command == "predict":
        from .engine import Predictor

        state = _read(args.state)
        question = json.loads(_read(args.question))
        print(json.dumps(Predictor.from_checkpoint(args.checkpoint, args.device).predict(state, question), indent=2))


def _read(value: str) -> str:
    return Path(value[1:]).read_text(encoding="utf-8") if value.startswith("@") else value


if __name__ == "__main__":
    main()
