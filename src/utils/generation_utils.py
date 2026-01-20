import torch
import numpy as np
import torch.nn.functional as F
from src.models.decoders.beam_search_dominik import beam_search_dominik

def generate_sequences(
        model, 
        num_sequences_per_input, 
        inputs, 
        tokenizer,
        y_init=None, 
        temperature=1.0,
        batch_size=None, 
        input_length = None,
        bos_idx=None,
        eos_idx=None,
        padding_idx=None,
        device=None,
        topk=1, 
        beam_width=5, 
        trim_to_eos=True, 
        sample_method="topk",
        fixed_residues = None,
        debug = False
    ):
    with torch.no_grad():
        if y_init == None:
            y_init = torch.ones((len(inputs), 1), dtype=torch.long) * bos_idx

        if sample_method == "topk":
            samples, probabilities = topk_generator(model,
                                                    num_sequences_per_input, 
                                                    inputs, 
                                                    y_init,
                                                    tokenizer,
                                                    input_length = input_length,
                                                    device = device,
                                                    temperature = temperature, 
                                                    batch_size = batch_size, 
                                                    topk = topk, 
                                                    trim_to_eos = trim_to_eos,
                                                    fixed_residues = fixed_residues,
                                                    debug = debug
                                    )
        elif sample_method == "beam":
            samples, probabilities = beam_generator(model,
                                                    num_sequences_per_input, 
                                                    inputs, 
                                                    y_init,
                                                    tokenizer,
                                                    input_length = input_length,
                                                    device = device,
                                                    temperature = temperature, 
                                                    batch_size = batch_size, 
                                                    beam_width = beam_width, 
                                                    trim_to_eos = trim_to_eos,
                                                    fixed_residues = fixed_residues,
                                                    debug = debug
                                    )
        else:
            raise NotImplementedError()
        
        if trim_to_eos:
            samples = samples.detach().cpu().numpy()
            for i in range(0, len(samples)):
                # Fidn the eos token
                indices = np.argwhere(samples[i]==eos_idx)
                if len(indices) == 0:
                    continue
                idx = indices[0][0]
                samples[i][idx+1:] = padding_idx
            
            samples = torch.from_numpy(samples).to(device)

        return samples, probabilities

def beam_generator(
        model, 
        num_sequences_per_input, 
        inputs, 
        y_inits, 
        tokenizer,
        input_length = None,
        device=None,
        temperature=1.0, 
        batch_size=None, 
        beam_width=1, 
        trim_to_eos=True, 
        fixed_residues = None, 
        debug = False
):
    y_inits = y_inits.to(device)
    inputs = inputs.to(device)
    outputs = None
    probabilities = None
    for i in range(len(inputs)):
        input = inputs[i].repeat(num_sequences_per_input, 1)
        y_init = y_inits[i].repeat(num_sequences_per_input, 1)

        fixed_residues_i = fixed_residues[i] if fixed_residues is not None else None
        
        out, probability = beam_search_dominik(
            model, 
            input, 
            Y_init = y_init, 
            predictions=input_length, 
            input_length=input_length,
            beam_width=beam_width, 
            temperature=temperature,
            tokenizer=tokenizer,
            fixed_residues=fixed_residues_i,
            device=device
            )
        out = out.squeeze(0)
        probability = probability.squeeze(0)
        # print(out)
        # print(probability)

        if outputs == None:
            outputs = out[:num_sequences_per_input]
            probabilities = probability[:num_sequences_per_input]
        else:
            outputs = torch.cat((outputs, out[:num_sequences_per_input]), dim=0)
            probabilities = torch.cat((probabilities, probability[:num_sequences_per_input]), dim=0)

    return outputs, probabilities

def topk_generator(
        model, 
        num_sequences_per_input, 
        inputs, 
        y_init, 
        tokenizer,
        input_length = None,
        device=None,
        temperature=1.0, 
        batch_size=None, 
        topk=1, 
        trim_to_eos=True, 
        fixed_residues = None, 
        debug = False
):
    with torch.no_grad():
        num_sequences = num_sequences_per_input * len(inputs)
        # padding is all ones
        samples = torch.ones(num_sequences, input_length, dtype=torch.int32).to(device) * y_init
        probabilities = torch.zeros(num_sequences, 1, dtype=torch.float).to(device)

        if batch_size is None:
            batch_size = num_sequences

        if batch_size > num_sequences:
            batch_size = num_sequences

        for idx in range(0, num_sequences, batch_size):
            input_sequences = y_init.to(device)
            # input_sequences = inputs[:,0].unsqueeze(
            #     dim=1
            # )
            # input_sequences = input_sequences.to(self.device)

            inputs = inputs.to(device)
            for i in range(input_length):
                
                # print(random.getstate())
                out = model.forward(inputs, input_sequences)
                out = out[:, -1, :] / temperature
                out = F.softmax(out, dim=-1)
                
                # out = F.log_softmax(out, dim=-1)

                top = torch.topk(out, topk)
                if debug:
                    print(input_sequences)
                    print(out)
                    print(top)
                
                # If we have fixed residues, we need to make sure that the we use the fixed residues
                if fixed_residues is not None:
                    for j in range(len(fixed_residues)):
                        if i in fixed_residues[j]:
                            # print(top.indices)
                            test = tokenizer.decode(top.indices[j, 0])
                            # print(test)
                            top.indices[j, 0] = tokenizer.encode(test, add_special_tokens=False)[1]
                            # top.indices[j, 0] = self.tokenizer.encode(fixed_residues[j][i], add_special_tokens=False)[1]
                            # top.indices[j, 0] = top.indices[j, 0]
                            # print(top.indices)
                            top.values[j, 0] = out[j, top.indices[j, 0]]

                new_input_sequences_i = torch.multinomial(top.values, num_samples=1)

                # new_input_sequences = top.indices[0, new_input_sequences_i]
                new_input_sequences = top.indices[np.arange(top.indices.shape[0]), new_input_sequences_i.squeeze()]
                probability = -torch.log(top.values[np.arange(top.values.shape[0]), new_input_sequences_i.squeeze()])

                new_input_sequences = new_input_sequences.reshape(-1, 1)
                probability = probability.reshape(-1, 1)
                
                samples[idx : idx + batch_size, i] = new_input_sequences.squeeze()
                probabilities[idx : idx + batch_size] += probability
                input_sequences = torch.cat(
                    (input_sequences, new_input_sequences), dim=1
                )
        # print(samples)
        # print(probabilities)
        return samples, probabilities