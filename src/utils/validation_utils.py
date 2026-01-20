import torch

def reconstruct_pt_sequences_from_softmax(outputs, output_sequences, input_sequences, tokenizer, batch_size, max_seq_len, vocab_size, device):
    prediction_probabilities, predicted_indices = torch.max(outputs, dim=1)
            
    reconstructed_sequences = torch.full((batch_size, 
                                            max_seq_len), 
                                            tokenizer.pad_token_id).to(device)
    predicted_sequences = torch.full((batch_size, 
                                            max_seq_len), 
                                            tokenizer.pad_token_id).to(device)
    
    for idx, tokens in enumerate(input_sequences):
        t_index_offset_target = 0
        t_index_offset_prediction = 0
        for t_index, token in enumerate(tokens):
            if token == tokenizer.eos_token_id:
                break
            if token == tokenizer.pad_token_id:
                continue
            if token > vocab_size:
                # Fill tokens in from the expected output and prediction
                mask_idx = torch.where(output_sequences[idx] == token)[0]
                mask_idx += 1
                reconstructed_sequences[idx][t_index + t_index_offset_target] = output_sequences[idx][mask_idx]
                mask_idx += 1
                # Check if there is more than one token to be added, if so add those tokens and adjust the offset for this tensor
                while output_sequences[idx][mask_idx] < vocab_size:
                    t_index_offset_target += 1
                    reconstructed_sequences[idx][t_index + t_index_offset_target] = output_sequences[idx][mask_idx]
                    mask_idx += 1
                    
                mask_idx = torch.where(predicted_sequences[idx] == token)[0]
                if mask_idx.numel() == 0:
                    # early in the training process this ID might be missing
                    continue
                mask_idx += 1
                predicted_sequences[idx][t_index + t_index_offset_prediction] = predicted_indices[idx][mask_idx]
                mask_idx += 1
                # Check if there is more than one token to be added, if so add those tokens and adjust the offset for this tensor
                while predicted_sequences[idx][mask_idx] < vocab_size:
                    t_index_offset_prediction += 1
                    predicted_sequences[idx][t_index + t_index_offset_prediction] = predicted_indices[idx][mask_idx]
                    mask_idx += 1
                
            else:
                reconstructed_sequences[idx][t_index + t_index_offset_target] = token
                predicted_sequences[idx][t_index + t_index_offset_prediction] = token

    return reconstructed_sequences, predicted_sequences, prediction_probabilities

def reconstruct_pt_sequences(output_sequences, input_sequences, tokenizer, batch_size, max_seq_len, vocab_size, device):
    predicted_sequences = torch.full((batch_size, 
                                            max_seq_len), 
                                            tokenizer.pad_token_id).to(device)

    for idx, tokens in enumerate(input_sequences):
        t_index_offset_prediction = 0
        for t_index, token in enumerate(tokens):
            if token == tokenizer.eos_token_id:
                break
            if token == tokenizer.pad_token_id:
                continue
            if token >= vocab_size:
                mask_idx = torch.where(output_sequences[idx] == token)[0]
                if mask_idx.numel() == 0:
                    # early in the training process this ID might be missing
                    continue
                elif mask_idx.numel() > 1:
                    mask_idx = mask_idx[0]
                mask_idx += 1
                if mask_idx >= output_sequences.size(1) or t_index + t_index_offset_prediction >= predicted_sequences.size(1):
                    continue
                predicted_sequences[idx][t_index + t_index_offset_prediction] = output_sequences[idx][mask_idx]
                mask_idx += 1
                # Check if there is more than one token to be added, if so add those tokens and adjust the offset for this tensor
                while mask_idx < output_sequences.size(1) and output_sequences[idx][mask_idx] < vocab_size:
                    t_index_offset_prediction += 1

                    # if out of bounds, break
                    if t_index + t_index_offset_prediction >= predicted_sequences.size(1):
                        break

                    predicted_sequences[idx][t_index + t_index_offset_prediction] = output_sequences[idx][mask_idx]
                    mask_idx += 1
                
            else:
                if t_index + t_index_offset_prediction >= predicted_sequences.size(1):
                        continue
                predicted_sequences[idx][t_index + t_index_offset_prediction] = token
    # raise NotImplementedError("This function is not fully implemented yet.")
    return predicted_sequences
