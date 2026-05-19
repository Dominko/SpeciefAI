import argparse
import fcntl
import os
import re

import polars as pl
from abnumber import Chain
from Bio.Seq import Seq


def _init_checkpoint_csv(checkpoint_csv, file, checkpoint_interval):
    """Scan the file once, recording the byte offset of each batch's first line."""
    batch_starts, byte_offsets = [], []
    with open(file, "rb") as f:
        line_num = 0
        while True:
            offset = f.tell()
            if not f.readline():
                break
            line_num += 1
            if (line_num - 1) % checkpoint_interval == 0:
                batch_starts.append(line_num)
                byte_offsets.append(offset)

    pl.DataFrame({
        "batch_start": batch_starts,
        "byte_offset": byte_offsets,
        "status": ["A"] * len(batch_starts),
    }).write_csv(checkpoint_csv)


def _claim_next_batch(checkpoint_csv):
    """Atomically mark the first A batch as B. Returns (batch_start, byte_offset) or None."""
    lock_path = checkpoint_csv + ".lock"
    with open(lock_path, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            df = pl.read_csv(checkpoint_csv)
            available = df.filter(pl.col("status") == "A")
            if available.is_empty():
                return None
            row = available.row(0, named=True)
            df = df.with_columns(
                pl.when(pl.col("batch_start") == row["batch_start"])
                .then(pl.lit("B"))
                .otherwise(pl.col("status"))
                .alias("status")
            )
            df.write_csv(checkpoint_csv)
            return row["batch_start"], row["byte_offset"]
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


def _mark_batch_done(checkpoint_csv, batch_start):
    lock_path = checkpoint_csv + ".lock"
    with open(lock_path, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            df = pl.read_csv(checkpoint_csv)
            df = df.with_columns(
                pl.when(pl.col("batch_start") == batch_start)
                .then(pl.lit("C"))
                .otherwise(pl.col("status"))
                .alias("status")
            )
            df.write_csv(checkpoint_csv)
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


def _process_batch(f, checkpoint_interval, scheme):
    """Read up to checkpoint_interval lines from the current file position and return a DataFrame."""
    position_df = pl.DataFrame({})
    for _ in range(checkpoint_interval):
        raw = f.readline()
        if not raw:
            break
        line = raw.decode().strip().split(",")
        species = line[0]
        dataset = line[1]
        chain_id = line[2]
        cdr1 = line[4]
        cdr2 = line[5]
        cdr3 = line[6]
        fr1 = line[7]
        fr2 = line[8]
        fr3 = line[9]
        fr4 = line[10]
        sequence = fr1 + cdr1 + fr2 + cdr2 + fr3 + cdr3 + fr4

        remainder = len(sequence) % 3
        if remainder:
            sequence = sequence[:-remainder]

        sequence_pt = Seq(sequence).translate()
        chain = Chain(sequence_pt, scheme=scheme)

        triplets = [sequence[i:i + 3] for i in range(0, len(sequence), 3)]
        row_dict = {
            str(pos)[1:]: triplet
            for triplet, (pos, _) in zip(triplets, chain.positions.items())
        }

        keys_to_remove = [
            k for k in row_dict
            if (num := "".join(ch for ch in k if ch.isdigit()))
            and (27 <= int(num) <= 38 or 56 <= int(num) <= 65 or 105 <= int(num) <= 117)
        ]
        for k in keys_to_remove:
            row_dict.pop(k, None)

        position_row = pl.DataFrame([row_dict]).with_columns([
            pl.lit(species).alias("species"),
            pl.lit(dataset).alias("dataset"),
            pl.lit(chain_id).alias("chain_id"),
            pl.lit(sequence).alias("sequence"),
            pl.lit(cdr1).alias("cdr1"),
            pl.lit(cdr2).alias("cdr2"),
            pl.lit(cdr3).alias("cdr3"),
        ])
        position_df = pl.concat([position_df, position_row], how="diagonal")

    return position_df


def process_file(file, output_folder, scheme="imgt", checkpoint_interval=1000, checkpoint_csv=None):
    if checkpoint_csv is not None and not os.path.exists(checkpoint_csv):
        _init_checkpoint_csv(checkpoint_csv, file, checkpoint_interval)
        print(f"Created checkpoint file: {checkpoint_csv}")

    with open(file, "rb") as f:
        while True:
            if checkpoint_csv is not None:
                result = _claim_next_batch(checkpoint_csv)
                if result is None:
                    print("No more batches available.")
                    break
                batch_start, byte_offset = result
                f.seek(byte_offset)
                print(f"Processing batch starting at line {batch_start}.")
            else:
                batch_start = 1

            position_df = _process_batch(f, checkpoint_interval, scheme)

            if position_df.is_empty():
                break

            output_path = os.path.join(output_folder, f"checkpoint_{batch_start}.parquet")
            position_df.write_parquet(output_path, compression="zstd")
            print(f"Batch {batch_start} written. Shape: {position_df.shape}")

            if checkpoint_csv is not None:
                _mark_batch_done(checkpoint_csv, batch_start)
            else:
                # No coordination file: sequential single-pass, exit when file exhausted
                if not f.read(1):
                    break
                f.seek(-1, os.SEEK_CUR)


def argument_parser():
    parser = argparse.ArgumentParser(description="Doggy AI project")
    parser.add_argument("--input_file", type=str, required=True)
    parser.add_argument("--output_folder", type=str, required=True)
    parser.add_argument("--scheme", type=str, default="imgt", required=False)
    parser.add_argument("--checkpoint_interval", type=int, default=1000, required=False)
    parser.add_argument("--checkpoint_csv", type=str, default=None, required=False)
    return parser.parse_args()


if __name__ == "__main__":
    args = argument_parser()
    process_file(args.input_file, args.output_folder, args.scheme, args.checkpoint_interval, args.checkpoint_csv)
