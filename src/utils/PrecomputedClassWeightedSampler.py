

import json
import os
import numpy as np


class PrecomputedClassWeightedSampler:
    def __init__(self, class_index_dir, batch_size, rebalance_strength=0.5):
        metadata_file = os.path.join(class_index_dir, 'metadata.json')
        with open(metadata_file, 'r') as f:
            metadata = json.load(f)
        
        self.class_counts = metadata['class_counts']
        self.index_dir = class_index_dir
        self.batch_size = batch_size
        
        print("Memory-mapping class indices...")
        
        self.class_indices = {}
        for label in self.class_counts.keys():
            filepath = os.path.join(class_index_dir, f"{label}.npy")
            print(f"  Mapping {label}...", end=' ')
            self.class_indices[label] = np.load(filepath, mmap_mode='r')
            print(f"{len(self.class_indices[label]):,} indices")
        
        # Calculate target distribution
        total = sum(self.class_counts.values())
        
        if rebalance_strength == 0.5:
            sqrt_weights = {c: np.sqrt(count) for c, count in self.class_counts.items()}
            sum_sqrt = sum(sqrt_weights.values())
            target_props = {c: w / sum_sqrt for c, w in sqrt_weights.items()}
        else:
            n_classes = len(self.class_counts)
            original = {c: count / total for c, count in self.class_counts.items()}
            uniform = {c: 1 / n_classes for c in self.class_counts}
            target_props = {}
            for c in self.class_counts:
                target_props[c] = (1 - rebalance_strength) * original[c] + rebalance_strength * uniform[c]
        
        sum_target = sum(target_props.values())
        target_props = {c: v / sum_target for c, v in target_props.items()}
        
        self.samples_per_class = {}
        for c in self.class_counts:
            self.samples_per_class[c] = max(1, int(batch_size * target_props[c]))
        
        total_samples = sum(self.samples_per_class.values())
        if total_samples != batch_size:
            diff = batch_size - total_samples
            largest_class = max(self.class_counts.keys(), key=lambda c: self.class_counts[c])
            self.samples_per_class[largest_class] += diff
        
        self._print_config()
    
    def _print_config(self):
        print("\n" + "="*80)
        print("Memory-Mapped Sampler Configuration")
        print("="*80)
        print(f"{'Species':<15} {'Total Count':<15} {'Samples/Batch':<15} {'% of Batch':<12}")
        print("-"*80)
        
        for species in sorted(self.class_counts.keys()):
            batch_pct = 100 * self.samples_per_class[species] / self.batch_size
            print(f"{species:<15} {self.class_counts[species]:>14,} "
                  f"{self.samples_per_class[species]:>14} "
                  f"{batch_pct:>10.2f}%")
        
        print("="*80 + "\n")
    
    def __iter__(self):
        """
        Generate batches - creates shuffled indices in memory
        """
        buffer_size = 100000
        
        # Initialize buffers for each class
        buffers = {}
        buffer_positions = {}
        
        for species in self.class_indices.keys():
            # Create initial shuffle buffer
            size = min(buffer_size, len(self.class_indices[species]))
            buffers[species] = np.random.choice(
                len(self.class_indices[species]), 
                size=size, 
                replace=False
            )
            buffer_positions[species] = 0
        
        max_batches = min(
            len(self.class_indices[species]) // self.samples_per_class[species]
            for species in self.class_indices.keys()
        )
        
        for batch_idx in range(max_batches):
            batch_indices = []
            
            for species, n_samples in self.samples_per_class.items():
                pos = buffer_positions[species]
                
                # Refill buffer if needed
                if pos + n_samples > len(buffers[species]):
                    size = min(buffer_size, len(self.class_indices[species]))
                    buffers[species] = np.random.choice(
                        len(self.class_indices[species]),
                        size=size,
                        replace=False
                    )
                    pos = 0
                    buffer_positions[species] = 0
                
                # Get indices from buffer
                selected_positions = buffers[species][pos:pos + n_samples]
                # Access actual indices from memory-mapped array
                selected_indices = self.class_indices[species][selected_positions]
                
                batch_indices.extend(selected_indices.tolist())
                buffer_positions[species] += n_samples
            
            np.random.shuffle(batch_indices)
            yield batch_indices
    
    def __len__(self):
        return min(
            len(self.class_indices[species]) // self.samples_per_class[species]
            for species in self.class_indices.keys()
        )