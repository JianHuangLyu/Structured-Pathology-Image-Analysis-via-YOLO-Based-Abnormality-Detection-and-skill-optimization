import json
import os
import argparse
from pathlib import Path
import math

def split_json_and_generate_commands(
    input_json: str,
    output_base_dir: str,
    num_shards: int,
    command_template: str,
    model_name: str
):
    input_path = Path(input_json)
    if not input_path.exists():
        print(f"Error: Input file {input_json} not found.")
        return

    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    total_items = len(data)
    print(f"Total items in {input_json}: {total_items}")
    print(f"Splitting into {num_shards} shards...")

    items_per_shard = math.ceil(total_items / num_shards)
    output_base = Path(output_base_dir)
    output_base.mkdir(parents=True, exist_ok=True)

    commands = []

    for i in range(num_shards):
        start_idx = i * items_per_shard
        end_idx = min((i + 1) * items_per_shard, total_items)
        
        if start_idx >= total_items:
            break

        shard_data = data[start_idx:end_idx]
        shard_dir = output_base / f"shard_{i}"
        shard_dir.mkdir(parents=True, exist_ok=True)
        
        shard_json_path = shard_dir / "items.json"
        with open(shard_json_path, 'w', encoding='utf-8') as f:
            json.dump(shard_data, f, ensure_ascii=False, indent=2)

        # Generate the command
        # Replace placeholders in the template
        cmd = command_template.format(
            data_root=shard_dir.absolute(),
            model=model_name,
            shard_idx=i,
            total_shards=num_shards
        )
        commands.append(cmd)
        print(f"Shard {i}: {len(shard_data)} items -> {shard_json_path}")

    print("\n" + "="*30)
    print("GENERATED COMMANDS (Copy these to new terminals):")
    print("="*30)
    for idx, c in enumerate(commands):
        print(f"\n# Terminal {idx + 1}")
        print(c)
    print("\n" + "="*30)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split JSON dataset and generate parallel execution commands.")
    parser.add_argument("--input", required=True, help="Path to the original items.json")
    parser.add_argument("--out_dir", required=True, help="Base directory to store shards")
    parser.add_argument("--shards", type=int, default=4, help="Number of shards to create")
    parser.add_argument("--model", required=True, help="Model name to pass to the command")
    parser.add_argument("--template", required=True, help="Command template. Use {data_root}, {model}, {shard_idx}, {total_shards}")

    args = parser.parse_args()

    split_json_and_generate_commands(
        args.input,
        args.out_dir,
        args.shards,
        args.template,
        args.model
    )
