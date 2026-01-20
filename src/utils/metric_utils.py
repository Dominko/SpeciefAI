import numpy as np


def normalise_metrics(metrics):
    if (metrics["num_valid"] != 0):
        metrics["avg_alignment_score_rna"] /= metrics["num_valid"]
        metrics["avg_alignment_loss_rna"] /= metrics["num_valid"]
        metrics["avg_alignment_identity_mismatch_rna"] /= metrics["num_valid"]
        metrics["avg_token_mismatch"] /= metrics["num_valid"]
        metrics["avg_alignment_score_protein"] /= metrics["num_valid"]
        metrics["avg_alignment_loss_protein"] /= metrics["num_valid"]
        metrics["avg_alignment_identity_mismatch_protein"] /= metrics["num_valid"]
        metrics["avg_alignment_log_probability"] /= metrics["num_valid"]
        # total_loss["avg_charge_at_pH7"] /= total_loss["num_valid"]
        # total_loss["avg_gravy"] /= total_loss["num_valid"]
        # total_loss["avg_instability_index"] /= total_loss["num_valid"]
        # total_loss["avg_molecular_weight"] /= total_loss["num_valid"]

        # total_loss["avg_charge_at_pH7_dev"] /= total_loss["num_valid"]
        # total_loss["avg_gravy_dev"] /= total_loss["num_valid"]
        # total_loss["avg_instability_index_dev"] /= total_loss["num_valid"]
        # total_loss["avg_molecular_weight_dev"] /= total_loss["num_valid"]
    if metrics["human_examples"] != 0:
        metrics["avg_alignment_loss_protein_human"] /= metrics["human_examples"]
        metrics["avg_alignment_loss_rna_human"] /= metrics["human_examples"]
    if metrics["canine_examples"] != 0:
        metrics["avg_alignment_loss_protein_canine"] /= metrics["canine_examples"]
        metrics["avg_alignment_loss_rna_canine"] /= metrics["canine_examples"]
    if metrics["alpaca_examples"] != 0:
        metrics["avg_alignment_loss_protein_alpaca"] /= metrics["alpaca_examples"]
        metrics["avg_alignment_loss_rna_alpaca"] /= metrics["alpaca_examples"]
    if metrics["mouse_examples"] != 0:
        metrics["avg_alignment_loss_protein_mouse"] /= metrics["mouse_examples"]
        metrics["avg_alignment_loss_rna_mouse"] /= metrics["mouse_examples"]

    if (metrics["num_examples"] != 0):
        metrics["combined_loss"] = metrics["combined_loss"] / metrics["num_examples"]

    metrics["perplexity"] = np.exp(metrics["combined_loss"])

    return metrics

def reset_metrics():
    metrics = {"combined_loss": 0, 
                "perplexity": 0,
                "avg_alignment_score_rna": 0,
                "avg_alignment_loss_rna": 0,
                "avg_alignment_identity_mismatch_rna": 0,
                "avg_token_mismatch": 0,
                "avg_alignment_score_protein": 0,
                "avg_alignment_loss_protein": 0,
                "avg_alignment_identity_mismatch_protein": 0,
                "avg_alignment_log_probability":0,
                "avg_alignment_loss_protein_human": 0,
                "avg_alignment_loss_protein_canine": 0,
                "avg_alignment_loss_protein_alpaca": 0,
                "avg_alignment_loss_protein_mouse": 0,
                "avg_alignment_loss_rna_human": 0,
                "avg_alignment_loss_rna_canine": 0,
                "avg_alignment_loss_rna_alpaca": 0,
                "avg_alignment_loss_rna_mouse": 0,
                'human_examples': 0,
                'canine_examples': 0,
                'alpaca_examples': 0,
                'mouse_examples': 0,
                # "avg_charge_at_pH7": 0,
                # "avg_gravy": 0,
                # "avg_instability_index": 0,
                # "avg_molecular_weight": 0,
                # "avg_charge_at_pH7_dev": 0,
                # "avg_gravy_dev": 0,
                # "avg_instability_index_dev": 0,
                # "avg_molecular_weight_dev": 0,
                "empty_sequences": 0,
                "not_aligned": 0,
                "num_examples": 0,
                "num_valid": 0,
                }
    return metrics
    