"""
Custom Supervised Fine-Tuning Trainer with Extended Metrics

This module extends the standard TRL SFTTrainer with custom metrics and logging
for monitoring reasoning model training quality.

Key Extensions:
    1. Format Accuracy: Tracks compliance with <think></think><answer></answer> structure
    2. Token Entropy: Monitors model uncertainty during generation
    3. Response Length: Prevents over-generation
    4. Interactive Logging: Wandb tables with prompt/completion/reward triplets

Usage:
    from CustomSFTTrainer import CustomSFTTrainer
    
    trainer = CustomSFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )
    trainer.train()

Metrics Logged:
    - mean_token_accuracy: Per-token prediction accuracy
    - format_accuracy: Percentage of properly formatted outputs
    - response_entropy_avg: Average Shannon entropy (measures uncertainty)
    - prediction_length: Average output length in words
"""

from trl import SFTTrainer
from transformers import Trainer
import torch
import re
import numpy as np
import wandb
import pandas as pd
import torch.nn.functional as F


class CustomSFTTrainer(SFTTrainer):
    """
    Extended SFT Trainer with custom metrics for reasoning models.
    
    Adds monitoring for:
    - Format compliance (think/answer tags)
    - Token entropy (uncertainty)
    - Response length (efficiency)
    - Interactive completion logging
    """
    
    def format_reward(self, completions):
        """
        Check if completions follow the required reasoning format.
        
        Expected pattern:
            </think>\s*<answer>.*?</answer>
        
        This ensures the model:
        1. Closes the thinking block properly
        2. Provides an answer block
        3. Separates reasoning from conclusion
        
        Args:
            completions: List of text completions to check
            
        Returns:
            numpy array of rewards (1.0 for correct format, 0.0 otherwise)
            
        Example:
            >>> trainer.format_reward(["</think>\n<answer>42</answer>"])
            array([1.0])
            >>> trainer.format_reward(["The answer is 42"])
            array([0.0])
        """
        # Regex pattern: </think> followed by optional whitespace, then <answer>...</answer>
        pattern = r"</think>\s*<answer>.*?</answer>"
        matches = [re.search(pattern, content, flags=re.DOTALL) for content in completions]
        rewards = [1.0 if match else 0.0 for match in matches]
        return np.array(rewards)
    
    def log_custom(self, prompts_to_log, completions_to_log, rewards):
        """
        Log interactive completion tables to Weights & Biases.
        
        Creates a table with columns:
        - step: Training step number
        - prompt: Input question/problem
        - completion: Model's generated response
        - reward: Format compliance score
        
        This enables:
        - Visual inspection of model outputs during training
        - Quality monitoring over time
        - Debugging format issues
        - Sharing results with team
        
        Args:
            prompts_to_log: List of input prompts
            completions_to_log: List of model completions
            rewards: List of format reward scores
            
        Note:
            Only logs from main process to avoid duplicate entries
        """
        # Only log from main process in distributed training
        if self.accelerator.is_main_process:
            if self.args.report_to and "wandb" in self.args.report_to and wandb.run is not None:

                # For logging
                table = {
                    "step": [str(self.state.global_step)] * len(rewards),
                    "prompt": prompts_to_log,
                    "completion": completions_to_log,
                    "reward": rewards,
                }
                df = pd.DataFrame(table)
                wandb.log({"completions": wandb.Table(dataframe=df)})

    def entropy_from_logits(self, logits, chunk_size: int = 1) -> torch.Tensor:
        """
        Compute Shannon entropy from logits without materializing full softmax.
        
        Shannon entropy H(p) = -∑ p(x) log p(x) measures the uncertainty of a
        probability distribution. Higher entropy = more uncertain predictions.
        
        Memory-efficient implementation:
        - Processes logits in chunks to avoid OOM on large batches
        - Uses log-space arithmetic for numerical stability
        - Returns entropy in nats (natural logarithm)
        
        Formula:
            For each token position:
            1. logits -> log_probs via log_softmax
            2. probs = exp(log_probs)
            3. entropy = -∑(probs * log_probs)
        
        Args:
            logits: Tensor of shape (..., vocab_size)
                   Entropy computed along last dimension
            chunk_size: Number of rows to process per iteration
                       Lower values = less memory, slower
                       
        Returns:
            Tensor of shape logits.shape[:-1] with entropy per position
            
        Example:
            >>> logits = torch.randn(32, 512, 50000)  # batch, seq_len, vocab
            >>> entropy = entropy_from_logits(logits, chunk_size=8)
            >>> entropy.shape
            torch.Size([32, 512])
            >>> entropy.mean()  # Average uncertainty
            tensor(3.14)  # Lower = more confident
        """
        # Compute entropy in chunks to manage memory
        # gradient tracking disabled since this is for logging only
        with torch.no_grad():
            per_token_entropies = []
            for logits_chunk in logits.split(chunk_size, dim=0):
                logps = F.log_softmax(logits_chunk, dim=-1)
                chunk_entropy = -(torch.exp(logps) * logps).sum(-1)
                per_token_entropies.extend(chunk_entropy)

            per_token_entropies = torch.stack(per_token_entropies)
        return per_token_entropies

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        Compute training loss with extended metrics tracking.
        
        This method:
        1. Computes standard cross-entropy loss (via parent class)
        2. Calculates token-level accuracy
        3. Measures response entropy (uncertainty)
        4. Checks format compliance
        5. Tracks response length
        6. Logs interactive completion tables
        
        All metrics are gathered across distributed processes and logged
        to the metrics dictionary for visualization.
        
        Args:
            model: The model being trained
            inputs: Batch of training inputs (input_ids, attention_mask, labels)
            return_outputs: Whether to return model outputs along with loss
            num_items_in_batch: Number of items in batch (for gradient accumulation)
            
        Returns:
            loss (Tensor): Scalar loss value
            OR
            (loss, outputs) if return_outputs=True
            
        Metrics Tracked:
            - num_tokens: Total tokens processed
            - mean_token_accuracy: Correct predictions / total predictions
            - response_entropy_avg: Average uncertainty in predictions
            - format_accuracy: Percentage of properly formatted outputs
            - prediction_length: Average response length in words
        """
        # Determine if we're in training or evaluation mode
        mode = "eval" if self.control.should_evaluate else "train"
        (loss, outputs) = Trainer.compute_loss(
            self, model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch
        )
        if mode == "train":
            # When using padding-free, the attention_mask is not present in the inputs, instead we have cu_seq_lens_q,
            # cu_seq_lens_k, and max_length_k, max_length_q and position_ids.
            if "attention_mask" in inputs:
                num_tokens_in_batch = self.accelerator.gather_for_metrics(inputs["attention_mask"].sum()).sum().item()
            elif "position_ids" in inputs:
                num_tokens_in_batch = (
                    self.accelerator.gather_for_metrics(torch.tensor(inputs["position_ids"].size(1))).sum().item()
                )
            else:
                raise ValueError("Expected 'attention_mask' or 'position_ids' in inputs.")
            self._total_train_tokens += num_tokens_in_batch
        self._metrics[mode]["num_tokens"] = [self._total_train_tokens]

        # Compute token accuracy if we have labels and if the model is not using Liger (no logits)
        if "labels" in inputs and not self.args.use_liger_kernel:
            shift_logits = outputs.logits[..., :-1, :].contiguous()
            shift_labels = inputs["labels"][..., 1:].contiguous()

            # Get predictions
            predictions = shift_logits.argmax(dim=-1)

            # custom logging start
            entropy_from_logits = self.entropy_from_logits(shift_logits)
            entropy_from_logits = self.accelerator.gather_for_metrics(entropy_from_logits.mean().unsqueeze(0))
            entropy_mean = entropy_from_logits.mean().item()
            self._metrics[mode]["response_entropy_avg"].append(entropy_mean)

            decode_inputs = self.processing_class.batch_decode(
                inputs["input_ids"], skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            decode_predictions = self.processing_class.batch_decode(predictions, skip_special_tokens=True)
            decode_inputs = self.accelerator.gather_for_metrics(decode_inputs)
            decode_predictions = self.accelerator.gather_for_metrics(decode_predictions)
            if self.accelerator.is_main_process:
                # for each response in decode_predictions, 
                # take everthing before the first </answer> tag, including </answer>
                rewards = self.format_reward([
                    re.split(r"</answer>", response, maxsplit=1)[0] + "</answer>" for response in decode_predictions
                ])
                format_accuracy = np.mean(rewards)
                self.log_custom(decode_inputs, decode_predictions, rewards)
                self._metrics[mode]["format_accuracy"].append(format_accuracy)
            # log prediction length
            prediction_lengths = [len(pred.split()) for pred in decode_predictions]
            prediction_lengths = self.accelerator.gather_for_metrics(prediction_lengths)
            if self.accelerator.is_main_process:
                self._metrics[mode]["prediction_length"].append(np.mean(prediction_lengths))
            # custom logging end

            # Create mask for non-padding tokens (assuming ignore_index is -100)
            mask = shift_labels != -100

            # Calculate accuracy only on non-padding tokens
            correct_predictions = (predictions == shift_labels) & mask
            total_tokens = mask.sum()
            correct_tokens = correct_predictions.sum()

            # Gather the correct_tokens and total_tokens across all processes
            correct_tokens = self.accelerator.gather_for_metrics(correct_tokens)
            total_tokens = self.accelerator.gather_for_metrics(total_tokens)

            # Compute the mean token accuracy and log it
            total_sum = total_tokens.sum()
            accuracy = (correct_tokens.sum() / total_sum).item() if total_sum > 0 else 0.0
            self._metrics[mode]["mean_token_accuracy"].append(accuracy)

        return (loss, outputs) if return_outputs else loss
    