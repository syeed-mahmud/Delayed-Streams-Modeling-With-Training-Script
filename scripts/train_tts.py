# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "moshi==0.2.11",
#     "torch",
#     "sphn",
#     "numpy",
#     "tqdm",
# ]
# ///
import argparse
import os
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import sphn
from tqdm import tqdm
import torchaudio
import torchaudio.transforms as T

from moshi.models.loaders import CheckpointInfo
from moshi.models.tts import DEFAULT_DSM_TTS_REPO, TTSModel, TokenIds

class TTSDataset(Dataset):
    def __init__(self, audio_dir, text_dir, tokenizer, frame_rate, max_duration=30):
        self.audio_paths = sorted(list(Path(audio_dir).glob("*.wav")) + list(Path(audio_dir).glob("*.mp3")))
        self.text_dir = Path(text_dir)
        self.tokenizer = tokenizer
        self.frame_rate = frame_rate
        self.max_duration = max_duration
        self.token_ids = TokenIds(tokenizer.vocab_size() + 1) # Assuming standard TokenIds initialization

    def __len__(self):
        return len(self.audio_paths)

    def __getitem__(self, idx):
        audio_path = self.audio_paths[idx]
        text_path = self.text_dir / (audio_path.stem + ".txt")
        
        if not text_path.exists():
            print(f"Warning: No text file found for {audio_path}")
            return None

        # Load Audio using torchaudio for easier resampling support
        # sphn is faster but torchaudio is more standard for transforms
        try:
            wav, sr = torchaudio.load(str(audio_path))
        except Exception as e:
            print(f"Error loading {audio_path}: {e}")
            return None

        # Resample if necessary
        if sr != self.frame_rate:
            resampler = T.Resample(sr, self.frame_rate)
            wav = resampler(wav)
        
        # Mix to mono if necessary
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
            
        # Normalize volume (simple peak normalization)
        if wav.abs().max() > 0:
            wav = wav / wav.abs().max() * 0.95

        # Load Text
        with open(text_path, 'r', encoding='utf-8') as f:
            text = f.read().strip()
        
        # Basic Text Normalization
        # Remove common punctuation that might confuse the simple splitter
        for char in [',', '.', '!', '?', '"', "'", ':', ';', '(', ')']:
            text = text.replace(char, "")
        
        # Tokenize
        words = text.split()
        
        return {
            "wav": wav,
            "words": words,
            "audio_path": str(audio_path)
        }

def collate_fn(batch):
    batch = [b for b in batch if b is not None]
    return batch

def heuristic_alignment(words, num_frames, tokenizer, token_ids):
    """
    Generates text_codes (input) and text_targets (labels) using uniform alignment.
    """
    targets = np.full(num_frames, token_ids.pad, dtype=np.int64)
    codes = []
    
    if not words:
        return np.array([token_ids.pad] * num_frames), targets

    # Distribute words evenly
    # We place a 'new_word' trigger at the start of each word's allocated slot.
    interval = num_frames / len(words)
    
    queue = []
    word_idx = 0
    
    for t in range(num_frames):
        # Check if we should start a new word
        # Logic: if t is close to word_idx * interval
        target_time = int(word_idx * interval)
        
        if t == target_time and word_idx < len(words):
            targets[t] = token_ids.new_word
            # Encode word
            word_tokens = tokenizer.encode(words[word_idx])
            queue.extend(word_tokens)
            word_idx += 1
        else:
            targets[t] = token_ids.pad
            
        # Determine input for NEXT step (which corresponds to current target's effect)
        # Wait, if targets[t] is new_word, it means at step t+1 we start feeding the word.
        # But we are constructing `codes` such that codes[t] matches targets[t]?
        # No, codes[t] is the input at step t.
        # The target at step t-1 determined codes[t].
        
        # Let's reconstruct the stream:
        # If targets[t] == new_word:
        #   The model predicts "new_word".
        #   The state machine (in inference) would then pop the word and feed it next.
        #   So codes[t+1] should be the first token of the word.
        
        pass

    # Re-loop to generate codes based on targets
    codes = []
    queue = []
    # Initial state?
    # We need to generate codes[0]...codes[num_frames-1]
    # codes[0] is usually determined by previous context or is padding.
    # Let's assume codes[0] is PAD.
    
    # We need to align:
    # Target[t] predicts what happens next.
    # If Target[t] == new_word, then codes[t+1] gets word tokens.
    
    # We need to fill `codes` array.
    # We iterate t from -1 to num_frames-2 to generate codes[0]..codes[num_frames-1]
    # But simpler:
    # Iterate t from 0 to num_frames-1.
    # Determine codes[t] based on targets[t-1] (conceptually).
    
    # Let's use a queue logic similar to StateMachine
    curr_queue = []
    word_tokens_list = [tokenizer.encode(w) for w in words]
    curr_word_idx = 0
    
    # We need to match the targets we generated.
    # targets[t] says "at step t, predict X".
    # If targets[t] is new_word, it means we consumed a word from script.
    
    # Let's regenerate targets and codes together to be consistent.
    targets = np.full(num_frames, token_ids.pad, dtype=np.int64)
    codes = np.full(num_frames, token_ids.pad, dtype=np.int64)
    
    for i, word in enumerate(words):
        # Start time for this word
        start_t = int(i * interval)
        if start_t >= num_frames: break
        
        targets[start_t] = token_ids.new_word
        
        # Now fill codes starting from start_t + 1
        w_tokens = tokenizer.encode(word)
        for j, token in enumerate(w_tokens):
            if start_t + 1 + j < num_frames:
                codes[start_t + 1 + j] = token
                
    return codes, targets

def train(args):
    device = torch.device(args.device)
    
    print("Loading model...")
    checkpoint_info = CheckpointInfo.from_hf_repo(args.hf_repo)
    # Load full TTS model
    tts_model = TTSModel.from_checkpoint_info(checkpoint_info, device=device)
    
    # We need the underlying LM and Mimi
    lm = tts_model.lm
    mimi = tts_model.mimi
    tokenizer = tts_model.tokenizer
    
    # Freeze Mimi
    mimi.requires_grad_(False)
    mimi.eval()
    
    # Setup Optimizer for LM
    optimizer = optim.AdamW(lm.parameters(), lr=args.lr)
    
    # Dataset
    dataset = TTSDataset(args.audio_dir, args.text_dir, tokenizer, mimi.frame_rate)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    
    print("Starting training...")
    lm.train()
    
    for epoch in range(args.epochs):
        total_loss = 0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{args.epochs}")
        
        for batch in pbar:
            if not batch: continue
            
            # Prepare batch
            # We need to process each item to get codes
            audio_codes_list = []
            text_codes_list = []
            text_targets_list = []
            
            for item in batch:
                wav = item['wav'].to(device)
                words = item['words']
                
                # Encode Audio
                with torch.no_grad():
                    # wav shape [1, T_samples]
                    # mimi encode expects [B, 1, T]
                    codes = mimi.encode(wav.unsqueeze(0)) # [1, K, T_frames]
                    codes = codes[0] # [K, T_frames]
                
                num_frames = codes.shape[1]
                
                # Align Text
                t_codes, t_targets = heuristic_alignment(words, num_frames, tokenizer, tts_model.machine.token_ids)
                
                audio_codes_list.append(codes)
                text_codes_list.append(torch.from_numpy(t_codes).to(device))
                text_targets_list.append(torch.from_numpy(t_targets).to(device))
            
            # Pad and Stack
            # Find max length
            max_len = max([c.shape[1] for c in audio_codes_list])
            
            # Pad audio codes with ...? Mimi doesn't have explicit pad token usually, but LM might.
            # LM uses token_ids.zero (-1) or similar?
            # Let's check TokenIds.zero = -1.
            # But codes are indices.
            # We can use 0 or a specific pad token.
            # Assuming 0 for now or repeat last?
            # Better to mask loss.
            
            # Construct batch tensors
            B = len(batch)
            K = audio_codes_list[0].shape[0]
            
            # Inputs
            batch_audio_codes = torch.full((B, K, max_len), 0, dtype=torch.long, device=device) # 0 as pad?
            batch_text_codes = torch.full((B, max_len), tts_model.machine.token_ids.pad, dtype=torch.long, device=device)
            
            # Targets
            batch_text_targets = torch.full((B, max_len), tts_model.machine.token_ids.pad, dtype=torch.long, device=device)
            batch_audio_targets = torch.full((B, K, max_len), -100, dtype=torch.long, device=device) # -100 for ignore index
            
            for i in range(B):
                length = audio_codes_list[i].shape[1]
                batch_audio_codes[i, :, :length] = audio_codes_list[i]
                batch_text_codes[i, :length] = text_codes_list[i]
                batch_text_targets[i, :length] = text_targets_list[i]
                batch_audio_targets[i, :, :length] = audio_codes_list[i]
            
            # Combine inputs for LM
            # LM expects [B, K+1, T] where index 0 is text
            # batch_text_codes is [B, T] -> [B, 1, T]
            batch_codes = torch.cat([batch_text_codes.unsqueeze(1), batch_audio_codes], dim=1)
            
            # Forward
            optimizer.zero_grad()
            
            # LMModel forward
            # Note: LMModel handles shifting internally for prediction?
            # Based on inspection:
            #   delayed_codes = _delay_sequence(codes)
            #   logits = ...
            #   logits[t] corresponds to codes[t] (prediction of).
            
            out = lm(batch_codes)
            
            # Loss
            # Audio Loss
            # out.logits: [B, K, T, card]
            # batch_audio_targets: [B, K, T]
            # We need to flatten
            loss_audio = nn.functional.cross_entropy(
                out.logits.reshape(-1, out.logits.shape[-1]),
                batch_audio_targets.reshape(-1),
                ignore_index=-100
            )
            
            # Text Loss
            # out.text_logits: [B, 1, T, text_card]
            # batch_text_targets: [B, T] -> [B, 1, T]
            loss_text = nn.functional.cross_entropy(
                out.text_logits.reshape(-1, out.text_logits.shape[-1]),
                batch_text_targets.unsqueeze(1).reshape(-1),
                ignore_index=-100 # If we had padding in targets
            )
            
            loss = loss_audio + loss_text
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix(loss=loss.item())
        
        print(f"Epoch {epoch+1} Average Loss: {total_loss / len(dataloader)}")
        
        # Save checkpoint
        if (epoch + 1) % args.save_interval == 0:
            save_path = Path(args.out_dir) / f"model_epoch_{epoch+1}.pt"
            torch.save(lm.state_dict(), save_path)
            print(f"Saved checkpoint to {save_path}")

def main():
    parser = argparse.ArgumentParser(description="Train/Finetune Kyutai TTS")
    parser.add_argument("--audio-dir", type=str, required=True, help="Directory containing .wav files")
    parser.add_argument("--text-dir", type=str, required=True, help="Directory containing .txt files (same basenames as audio)")
    parser.add_argument("--hf-repo", type=str, default=DEFAULT_DSM_TTS_REPO, help="Base model repo")
    parser.add_argument("--out-dir", type=str, default="checkpoints", help="Output directory")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save-interval", type=int, default=1)
    
    args = parser.parse_args()
    
    os.makedirs(args.out_dir, exist_ok=True)
    train(args)

if __name__ == "__main__":
    main()
