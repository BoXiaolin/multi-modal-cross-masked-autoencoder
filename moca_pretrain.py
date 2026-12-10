"""
MoCA (Multi-modal Cross-masked Autoencoder) Pre-training - 3 Channels Version with CLS Token
Based on "MoCA: Multi-modal Cross-masked Autoencoder for Digital Health Measurements" (Ryu et al., 2025)

Modified to use only 3 channels: CGM, Heart Rate, Stress

Key differences from TiMAE:
1. Cross-modality masking: each channel is masked INDEPENDENTLY
2. Channel-independent tokenization: separate embedding for each channel
3. 2D positional encoding: (time, channel) 
4. Uses 3 channels: CGM, Heart Rate, Stress (indices 0, 1, 2)
5. **NEW**: CLS token for global representation
"""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


# ============================================================================
# 1. Dataset (Use 3 channels: CGM, Heart Rate, Stress)
# ============================================================================

class PhysiologicalDatasetMultiModal(Dataset):
    """Load first 3 channels (CGM, Heart Rate, Stress) for MoCA pre-training."""
    
    def __init__(self, file_path, verbose=True):
        data = np.load(file_path, allow_pickle=True)
        features = torch.tensor(data['features'], dtype=torch.float32)
        
        # **KEY CHANGE**: Only use first 3 channels (CGM, Heart Rate, Stress)
        # Original shape: (N, 288, 5) -> New shape: (N, 288, 3)
        self.features = features[:, :, :3]
        
        # Channel-wise normalisation is applied in preprocessing, not here, so
        # the arrays in the npz are already standardised. Three channels on
        # very different scales -- glucose in mg/dL, heart rate in bpm and a
        # unitless stress index -- share one reconstruction loss, so without
        # it the loss would be dominated by whichever channel has the largest
        # variance and the other two would barely train.
        
        if verbose:
            print(f"Loaded {len(self.features)} samples, shape: {self.features.shape}")
            print(f"Using 3 channels: CGM (ch0), Heart Rate (ch1), Stress (ch2)")
    
    def __len__(self):
        return self.features.shape[0]
    
    def __getitem__(self, idx):
        return self.features[idx]  # (288, 3)


# ============================================================================
# 2. Positional Encoding (2D: temporal + channel)
# ============================================================================

def get_2d_sincos_pos_embed(embed_dim: int, n_patches: int, n_channels: int) -> torch.Tensor:
    """
    Generate 2D sinusoidal positional embeddings for (time, channel).
    
    This creates embeddings that encode both:
    - Temporal position: which patch in the time sequence (0 to n_patches-1)
    - Channel position: which modality/channel (0 to n_channels-1)
    
    Args:
        embed_dim: embedding dimension (must be divisible by 4)
        n_patches: number of patches per channel (temporal dimension)
        n_channels: number of channels/modalities (channel dimension)
    
    Returns:
        pos_embed: (C*P, D) positional embeddings
                   Flattened in channel-major order: [ch0_p0, ch0_p1, ..., ch1_p0, ch1_p1, ...]
    """
    assert embed_dim % 4 == 0, "embed_dim must be divisible by 4 for 2D positional encoding"

    # Create grids for channel and time dimensions
    # grid_c: channel indices (0, 1, 2, ..., C-1)
    # grid_t: time/patch indices (0, 1, 2, ..., P-1)
    grid_c = torch.arange(n_channels, dtype=torch.float32)
    grid_t = torch.arange(n_patches, dtype=torch.float32)
    
    # Create 2D mesh grid: (C, P)
    # Each point (c, p) represents patch p in channel c
    grid_c, grid_t = torch.meshgrid(grid_c, grid_t, indexing="ij")
    
    # Flatten to 1D: (C*P,)
    # Order: [ch0_p0, ch0_p1, ..., ch0_pN, ch1_p0, ch1_p1, ..., chM_pN]
    grid_c = grid_c.reshape(-1)  # Channel index for each token
    grid_t = grid_t.reshape(-1)  # Time index for each token
    
    # Create frequency bands for sinusoidal encoding
    # omega decreases exponentially: [1/10000^0, 1/10000^(1/D), ..., 1/10000^((D-1)/D)]
    omega = torch.arange(embed_dim // 4, dtype=torch.float32)
    omega = 1.0 / (10000 ** (omega / (embed_dim / 4.0)))
    
    # Apply sinusoidal encoding to time dimension
    # out_t: (C*P, D/4) - temporal encoding
    out_t = torch.einsum("n,d->nd", grid_t, omega)
    
    # Apply sinusoidal encoding to channel dimension  
    # out_c: (C*P, D/4) - channel encoding
    out_c = torch.einsum("n,d->nd", grid_c, omega)
    
    # Concatenate: [sin(time), cos(time), sin(channel), cos(channel)]
    # Final shape: (C*P, D)
    # Structure: [sin(time):D/4, cos(time):D/4, sin(channel):D/4, cos(channel):D/4]
    pos_embed = torch.cat([
        torch.sin(out_t),   # Temporal sine components (D/4)
        torch.cos(out_t),   # Temporal cosine components (D/4)
        torch.sin(out_c),   # Channel sine components (D/4)
        torch.cos(out_c)    # Channel cosine components (D/4)
    ], dim=1)
    
    return pos_embed


# ============================================================================
# 3. Transformer Block
# ============================================================================

class TransformerBlock(nn.Module):
    """
    Transformer block with Pre-Norm -> Attention -> Add -> Post-Norm -> MLP -> Add
    """
    
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        
        # MLP
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        
        # Norms
        self.pre_norm = nn.LayerNorm(d_model)
        self.post_norm = nn.LayerNorm(d_model)
        
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
    
    def forward(self, src):
        # Pre-Norm -> Attention -> Add
        src2 = self.pre_norm(src)
        src2 = self.self_attn(src2, src2, src2)[0]
        src = src + self.dropout1(src2)
        
        # Post-Norm -> MLP -> Add
        src2 = self.post_norm(src)
        src2 = self.linear2(self.dropout(F.gelu(self.linear1(src2))))
        src = src + self.dropout2(src2)
        
        return src


# ============================================================================
# 4. MoCA Model with CLS Token
# ============================================================================

class MoCA(nn.Module):
    """
    MoCA: Multi-modal Cross-masked Autoencoder (3-channel version with CLS token)
    
    Key components:
    1. Channel-independent tokenization
    2. Cross-modality masking (each channel masked independently)
    3. 2D positional encoding (time + channel)
    4. Asymmetric encoder-decoder
    5. **NEW**: CLS token for global representation
    """
    
    def __init__(
        self,
        seq_len=288,           # L: sequence length
        n_channels=3,          # C: number of modalities (CHANGED from 5 to 3)
        patch_len=20,          # Lp: patch size
        d_model=128,           # D: encoder embedding dim
        dec_dim=64,            # decoder embedding dim (lighter)
        enc_layers=4,          # encoder depth
        dec_layers=2,          # decoder depth
        n_heads=8,             # number of attention heads (encoder)
        dec_heads=4,           # number of attention heads (decoder)
        mask_ratio=0.75,       # masking ratio
        dropout=0.1,
        use_cls_token=True     # **NEW**: whether to use CLS token
    ):
        super().__init__()
        
        self.seq_len = seq_len
        self.n_channels = n_channels
        self.patch_len = patch_len
        self.d_model = d_model
        self.mask_ratio = mask_ratio
        self.use_cls_token = use_cls_token
        
        # Calculate number of patches per channel (non-overlapping)
        self.n_patches = seq_len // patch_len  # P (integer division)
        self.n_tokens = self.n_channels * self.n_patches  # C * P
        
        # Calculate actual sequence length used
        self.seq_len_used = self.n_patches * patch_len
        
        # ===== Tokenization =====
        self.patch_embed = nn.Linear(patch_len, d_model)
        
        # ===== CLS Token =====
        if self.use_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
            nn.init.trunc_normal_(self.cls_token, std=0.02)
        
        # ===== Positional Encoding =====
        self.register_buffer(
            'pos_embed',
            get_2d_sincos_pos_embed(d_model, self.n_patches, n_channels).unsqueeze(0)
        )
        
        # CLS token positional embedding (learnable)
        if self.use_cls_token:
            self.cls_pos_embed = nn.Parameter(torch.zeros(1, 1, d_model))
            nn.init.trunc_normal_(self.cls_pos_embed, std=0.02)
        
        # ===== Encoder =====
        self.encoder = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_model * 4, dropout)
            for _ in range(enc_layers)
        ])
        self.enc_norm = nn.LayerNorm(d_model)
        
        # ===== Decoder =====
        self.dec_embed = nn.Linear(d_model, dec_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dec_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        
        # Decoder positional encoding
        self.register_buffer(
            'dec_pos_embed',
            get_2d_sincos_pos_embed(dec_dim, self.n_patches, n_channels).unsqueeze(0)
        )
        
        # Decoder CLS token positional embedding
        if self.use_cls_token:
            self.dec_cls_pos_embed = nn.Parameter(torch.zeros(1, 1, dec_dim))
            nn.init.trunc_normal_(self.dec_cls_pos_embed, std=0.02)
        
        self.decoder = nn.ModuleList([
            TransformerBlock(dec_dim, dec_heads, dec_dim * 4, dropout)
            for _ in range(dec_layers)
        ])
        self.dec_norm = nn.LayerNorm(dec_dim)
        
        # ===== Prediction head =====
        self.pred_head = nn.Linear(dec_dim, patch_len)
    
    def patchify(self, x):
        """
        Convert time series to patches (non-overlapping windows).
        
        Args:
            x: (B, L, C) - input time series
        
        Returns:
            patches: (B, C, P, Lp)
        """
        B, L, C = x.shape
        Lp = self.patch_len
        
        # Calculate how many complete patches we can create
        P = L // Lp  # Integer division
        
        # Truncate to length that is divisible by patch_len
        L_truncated = P * Lp
        x = x[:, :L_truncated, :]  # (B, L_truncated, C)
        
        # Reshape: (B, L_truncated, C) -> (B, C, L_truncated) -> (B, C, P, Lp)
        x = x.permute(0, 2, 1)  # (B, C, L_truncated)
        x = x.reshape(B, C, P, Lp)
        
        return x
    
    def cross_modality_masking(self, B, device):
        """
        Cross-modality masking: each channel is masked INDEPENDENTLY.
        
        Args:
            B: batch size
            device: torch device
        
        Returns:
            mask: (B, C*P) binary tensor (1 = keep, 0 = remove)
            ids_restore: (B, C*P) indices to restore original order
            ids_keep: (B, n_keep) indices of kept tokens
        """
        C = self.n_channels
        P = self.n_patches
        n_keep_per_channel = int(P * (1 - self.mask_ratio))
        
        # Draw an independent permutation for every (sample, channel) pair at
        # once. The nested Python loop this replaces ran B*C argsorts per
        # batch, which at batch 256 and three channels is 768 kernel launches
        # for work a single batched argsort does.
        noise = torch.rand(B, C, P, device=device)
        ids_shuffle = torch.argsort(noise, dim=-1)
        mask = torch.zeros(B, C, P, device=device)
        mask.scatter_(-1, ids_shuffle[..., :n_keep_per_channel], 1.0)
        
        # Flatten to (B, C*P)
        mask = mask.reshape(B, C * P)
        
        # Generate ids_restore and ids_keep
        ids_shuffle = torch.argsort(mask, dim=1, descending=True)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        
        n_keep = int(C * P * (1 - self.mask_ratio))
        ids_keep = ids_shuffle[:, :n_keep]
        
        # Binary mask for loss: 0 = keep, 1 = remove
        mask_binary = 1 - mask
        
        return mask_binary, ids_restore, ids_keep
    
    def forward(self, x):
        """
        Forward pass for pre-training.
        
        Args:
            x: (B, L, C) - input time series (C=3 for CGM, HR, Stress)
        
        Returns:
            pred: (B, C*P, Lp) - predicted patches
            target: (B, C*P, Lp) - target patches
            mask: (B, C*P) - binary mask (1 = masked, 0 = visible)
        """
        B = x.shape[0]
        
        # ===== Step 1: Patchify =====
        patches = self.patchify(x)  # (B, C, P, Lp) where C=3
        _, C, P, Lp = patches.shape
        
        # Flatten to (B, C*P, Lp) for processing
        patches_flat = patches.reshape(B, C * P, Lp)
        
        # ===== Step 2: Patch Embedding =====
        x_embed = self.patch_embed(patches_flat)  # (B, C*P, D)
        
        # ===== Step 3: Cross-modality Masking =====
        mask, ids_restore, ids_keep = self.cross_modality_masking(B, x.device)
        
        # Gather visible tokens
        x_vis = torch.gather(
            x_embed, dim=1,
            index=ids_keep.unsqueeze(-1).expand(-1, -1, self.d_model)
        )  # (B, n_visible, D)
        
        # ===== Step 4: Add Positional Encoding to visible tokens =====
        # Gather positional embeddings for visible tokens
        pos_embed_vis = torch.gather(
            self.pos_embed.expand(B, -1, -1), dim=1,
            index=ids_keep.unsqueeze(-1).expand(-1, -1, self.d_model)
        )
        x_vis = x_vis + pos_embed_vis
        
        # ===== Step 5: Add CLS token =====
        if self.use_cls_token:
            cls_tokens = self.cls_token.expand(B, -1, -1)  # (B, 1, D)
            cls_tokens = cls_tokens + self.cls_pos_embed  # Add positional embedding
            x_vis = torch.cat([cls_tokens, x_vis], dim=1)  # (B, 1+n_visible, D)
        
        # ===== Step 6: Encoder =====
        latent = x_vis
        for enc_layer in self.encoder:
            latent = enc_layer(latent)
        latent = self.enc_norm(latent)  # (B, 1+n_visible, D) or (B, n_visible, D)
        
        # ===== Step 7: Decoder =====
        # Separate CLS token if present
        if self.use_cls_token:
            cls_latent = latent[:, :1, :]  # (B, 1, D)
            latent_patches = latent[:, 1:, :]  # (B, n_visible, D)
        else:
            latent_patches = latent
        
        # Project to decoder dimension
        latent_dec = self.dec_embed(latent_patches)  # (B, n_visible, dec_dim)
        
        # Append mask tokens
        n_masked = C * P - latent_dec.shape[1]
        mask_tokens = self.mask_token.repeat(B, n_masked, 1)
        x_full = torch.cat([latent_dec, mask_tokens], dim=1)  # (B, C*P, dec_dim)
        
        # Unshuffle: restore original order
        x_full = torch.gather(
            x_full, dim=1,
            index=ids_restore.unsqueeze(-1).expand(-1, -1, x_full.shape[2])
        )
        
        # Add positional encoding
        x_full = x_full + self.dec_pos_embed.expand(B, -1, -1)
        
        # Add CLS token back to decoder if used
        if self.use_cls_token:
            cls_dec = self.dec_embed(cls_latent)  # (B, 1, dec_dim)
            cls_dec = cls_dec + self.dec_cls_pos_embed
            x_full = torch.cat([cls_dec, x_full], dim=1)  # (B, 1+C*P, dec_dim)
        
        # Decoder blocks
        decoded = x_full
        for dec_layer in self.decoder:
            decoded = dec_layer(decoded)
        decoded = self.dec_norm(decoded)  # (B, 1+C*P, dec_dim) or (B, C*P, dec_dim)
        
        # Remove CLS token from decoder output
        if self.use_cls_token:
            decoded = decoded[:, 1:, :]  # (B, C*P, dec_dim)
        
        # ===== Step 8: Prediction =====
        pred = self.pred_head(decoded)  # (B, C*P, Lp)
        
        return pred, patches_flat, mask
    
    def get_cls_token(self, x):
        """
        Extract CLS token representation (for inference/fine-tuning).
        
        Args:
            x: (B, L, C) - input time series
        
        Returns:
            cls_repr: (B, D) - CLS token representation
        """
        if not self.use_cls_token:
            raise ValueError("CLS token is not enabled for this model")
        
        B = x.shape[0]
        
        # Patchify
        patches = self.patchify(x)
        _, C, P, Lp = patches.shape
        patches_flat = patches.reshape(B, C * P, Lp)
        
        # Patch embedding
        x_embed = self.patch_embed(patches_flat)
        
        # Add positional encoding (no masking)
        x_embed = x_embed + self.pos_embed.expand(B, -1, -1)
        
        # Add CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        cls_tokens = cls_tokens + self.cls_pos_embed
        x_full = torch.cat([cls_tokens, x_embed], dim=1)
        
        # Encoder
        latent = x_full
        for enc_layer in self.encoder:
            latent = enc_layer(latent)
        latent = self.enc_norm(latent)
        
        # Extract CLS token
        cls_repr = latent[:, 0, :]  # (B, D)
        
        return cls_repr


# ============================================================================
# 5. Loss & Training
# ============================================================================

def masked_mse_loss(pred, target, mask):
    """
    Compute MSE loss on ALL patches (both masked and visible).
    
    This differs from standard MAE which only computes loss on masked regions.
    Computing loss on all patches helps improve reconstruction quality in visible regions.
    
    Args:
        pred: (B, N, Lp)
        target: (B, N, Lp)
        mask: (B, N) - binary (1 = masked, 0 = visible) [not used in this version]
    
    Returns:
        loss: scalar
    """
    loss = (pred - target) ** 2
    loss = loss.mean()  # Mean over all patches and features
    return loss


def weighted_mse_loss(pred, target, mask, masked_weight=1.0, visible_weight=0.5):
    """
    Compute weighted MSE loss with different weights for masked and visible regions.
    
    This is an alternative loss that emphasizes masked regions while still
    optimizing visible regions.
    
    Args:
        pred: (B, N, Lp)
        target: (B, N, Lp)
        mask: (B, N) - binary (1 = masked, 0 = visible)
        masked_weight: weight for masked regions
        visible_weight: weight for visible regions
    
    Returns:
        loss: scalar
    """
    loss = (pred - target) ** 2
    loss = loss.mean(dim=-1)  # (B, N)
    
    # Compute loss for masked and visible regions separately
    loss_masked = (loss * mask).sum() / (mask.sum() + 1e-8)
    
    mask_visible = 1 - mask
    loss_visible = (loss * mask_visible).sum() / (mask_visible.sum() + 1e-8)
    
    # Weighted combination
    total_loss = masked_weight * loss_masked + visible_weight * loss_visible
    
    return total_loss


def train_epoch(model, loader, optimizer, device, loss_type='all', visible_weight=0.5, debug=False, debug_batches=0):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    
    for b_idx, batch in enumerate(loader):
        batch = batch.to(device)  # (B, 288, 3)
        
        optimizer.zero_grad()
        
        # Forward
        pred, target, mask = model(batch)
        
        # Compute loss based on loss_type
        if loss_type == 'all':
            loss = masked_mse_loss(pred, target, mask)
        elif loss_type == 'masked':
            # Original MAE-style loss (only masked regions)
            loss_sq = (pred - target) ** 2
            loss_sq = loss_sq.mean(dim=-1)
            loss = (loss_sq * mask).sum() / (mask.sum() + 1e-8)
        elif loss_type == 'weighted':
            loss = weighted_mse_loss(pred, target, mask, masked_weight=1.0, visible_weight=visible_weight)
        else:
            raise ValueError(f"Unknown loss_type: {loss_type}")
        
        # Backward
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
        # Debug
        if debug and b_idx < debug_batches:
            with torch.no_grad():
                mask_ratio = mask.float().mean().item()
                print(f"\n[DEBUG train] batch={b_idx}")
                print(f"  pred shape: {pred.shape}, target shape: {target.shape}")
                print(f"  mask ratio: {mask_ratio:.4f} (expected: {model.mask_ratio:.4f})")
                print(f"  loss ({loss_type}): {loss.item():.6e}")
                print(f"  target range: [{target.min().item():.4f}, {target.max().item():.4f}]")
                print(f"  pred range: [{pred.min().item():.4f}, {pred.max().item():.4f}]")
    
    return total_loss / len(loader)


def validate(model, loader, device, loss_type='all', visible_weight=0.5, debug=False, debug_batches=0):
    """Validate."""
    model.eval()
    total_loss = 0.0
    
    # Fix seed for reproducibility
    rng_state = torch.get_rng_state()
    if torch.cuda.is_available():
        cuda_rng_state = torch.cuda.get_rng_state()
    
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
    
    with torch.no_grad():
        for b_idx, batch in enumerate(loader):
            batch = batch.to(device)
            
            pred, target, mask = model(batch)
            
            # Compute loss based on loss_type
            if loss_type == 'all':
                loss = masked_mse_loss(pred, target, mask)
            elif loss_type == 'masked':
                loss_sq = (pred - target) ** 2
                loss_sq = loss_sq.mean(dim=-1)
                loss = (loss_sq * mask).sum() / (mask.sum() + 1e-8)
            elif loss_type == 'weighted':
                loss = weighted_mse_loss(pred, target, mask, masked_weight=1.0, visible_weight=visible_weight)
            else:
                raise ValueError(f"Unknown loss_type: {loss_type}")
            
            total_loss += loss.item()
            
            if debug and b_idx < debug_batches:
                mask_ratio = mask.float().mean().item()
                print(f"\n[DEBUG val] batch={b_idx}")
                print(f"  mask ratio: {mask_ratio:.4f}")
                print(f"  loss ({loss_type}): {loss.item():.6e}")
    
    # Restore RNG state
    torch.set_rng_state(rng_state)
    if torch.cuda.is_available():
        torch.cuda.set_rng_state(cuda_rng_state)
    
    return total_loss / len(loader)


def adjust_learning_rate(optimizer, epoch, args):
    """Cosine learning rate schedule with linear warmup."""
    if epoch < args.warmup_epochs:
        # Linear warmup
        lr = args.lr * epoch / args.warmup_epochs
    else:
        # Cosine decay
        progress = (epoch - args.warmup_epochs) / (args.epochs - args.warmup_epochs)
        lr = args.min_lr + (args.lr - args.min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))
    
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    
    return lr


# ============================================================================
# 6. Main
# ============================================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='MoCA Pre-training (3 Channels with CLS Token)')
    
    # Data
    parser.add_argument('--train_data', type=str, default='preprocessed_data/final/train.npz')
    parser.add_argument('--val_data', type=str, default='preprocessed_data/final/val.npz')
    
    # Model architecture
    parser.add_argument('--d_model', type=int, default=128, help='Encoder embedding dim')
    parser.add_argument('--dec_dim', type=int, default=64, help='Decoder embedding dim')
    parser.add_argument('--patch_len', type=int, default=4, help='Patch length')
    parser.add_argument('--enc_layers', type=int, default=4, help='Encoder depth')
    parser.add_argument('--dec_layers', type=int, default=2, help='Decoder depth')
    parser.add_argument('--n_heads', type=int, default=8, help='Number of attention heads (encoder)')
    parser.add_argument('--dec_heads', type=int, default=4, help='Number of attention heads (decoder)')
    parser.add_argument('--mask_ratio', type=float, default=0.75, help='Masking ratio')
    parser.add_argument('--use_cls_token', action='store_true', default=True, help='Use CLS token')
    parser.add_argument('--no_cls_token', action='store_false', dest='use_cls_token', help='Disable CLS token')
    
    # Loss function
    parser.add_argument('--loss_type', type=str, default='all', choices=['all', 'masked', 'weighted'],
                       help='Loss type: all=loss on all patches, masked=loss on masked only (MAE), weighted=weighted combination')
    parser.add_argument('--visible_weight', type=float, default=0.5,
                       help='Weight for visible region loss (only used with --loss_type weighted)')
    
    # Training
    parser.add_argument('--epochs', type=int, default=1500, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=50, help='Batch size')
    parser.add_argument('--lr', type=float, default=5e-4, help='Learning rate')
    parser.add_argument('--min_lr', type=float, default=1e-6, help='Minimum LR for cosine decay')
    parser.add_argument('--warmup_epochs', type=int, default=50, help='Warmup epochs')
    parser.add_argument('--weight_decay', type=float, default=0.05, help='Weight decay')
    parser.add_argument('--patience', type=int, default=30, help='Early stopping patience')
    
    # Misc
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'mps', 'cpu'])
    parser.add_argument('--save_dir', type=str, default='./moca_checkpoints')
    parser.add_argument('--model_name', type=str, default='moca_3ch_best_allpatchloss.pth')
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')
    parser.add_argument('--log_file', type=str, default=None, help='Path to log file')
    parser.add_argument('--save_every', type=int, default=0, help='Save checkpoint every N epochs')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    parser.add_argument('--debug_every', type=int, default=10, help='Debug every N epochs')
    parser.add_argument('--debug_batches', type=int, default=1, help='Number of batches to debug')
    
    args = parser.parse_args()
    
    # Setup logging
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    if args.log_file is None:
        args.log_file = save_dir / 'training.log'
    else:
        args.log_file = Path(args.log_file)
    
    # Create logger
    import logging
    import sys
    
    logger = logging.getLogger('MoCA_3CH')
    logger.setLevel(logging.INFO)
    logger.handlers = []
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter('%(message)s')
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)
    
    # File handler
    file_handler = logging.FileHandler(args.log_file, mode='a')
    file_handler.setLevel(logging.INFO)
    file_formatter = logging.Formatter('%(asctime)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    file_handler.setFormatter(file_formatter)
    logger.addHandler(file_handler)
    
    def log(msg):
        """Log to both console and file."""
        logger.info(msg)
    
    # Log training configuration
    log("=" * 70)
    log("MoCA Pre-training Configuration (3 Channels Version with CLS Token)")
    log("=" * 70)
    log(f"Channels: CGM, Heart Rate, Stress (first 3 channels)")
    log(f"CLS Token: {'Enabled' if args.use_cls_token else 'Disabled'}")
    log(f"Device: {args.device}")
    log(f"Save directory: {save_dir}")
    log(f"Log file: {args.log_file}")
    log(f"Model configuration:")
    log(f"  - n_channels: 3 (CGM, HR, Stress)")
    log(f"  - use_cls_token: {args.use_cls_token}")
    log(f"  - d_model: {args.d_model}")
    log(f"  - dec_dim: {args.dec_dim}")
    log(f"  - patch_len: {args.patch_len}")
    log(f"  - enc_layers: {args.enc_layers}")
    log(f"  - dec_layers: {args.dec_layers}")
    log(f"  - n_heads: {args.n_heads}")
    log(f"  - dec_heads: {args.dec_heads}")
    log(f"  - mask_ratio: {args.mask_ratio}")
    log(f"Loss configuration:")
    log(f"  - loss_type: {args.loss_type}")
    if args.loss_type == 'weighted':
        log(f"  - visible_weight: {args.visible_weight}")
    log(f"Training configuration:")
    log(f"  - epochs: {args.epochs}")
    log(f"  - batch_size: {args.batch_size}")
    log(f"  - lr: {args.lr}")
    log(f"  - weight_decay: {args.weight_decay}")
    log(f"  - warmup_epochs: {args.warmup_epochs}")
    log(f"  - patience: {args.patience}")
    if args.resume:
        log(f"  - resume: {args.resume}")
    log("=" * 70)
    
    # Device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    log(f"\nUsing device: {device}")
    if torch.cuda.is_available():
        log(f"GPU: {torch.cuda.get_device_name(0)}")
        log(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    # Load data
    log("\nLoading data...")
    train_ds = PhysiologicalDatasetMultiModal(args.train_data)
    val_ds = PhysiologicalDatasetMultiModal(args.val_data)
    
    train_loader = DataLoader(
        train_ds, 
        batch_size=args.batch_size, 
        shuffle=True, 
        drop_last=True,
        num_workers=4,
        pin_memory=True if device.type == 'cuda' else False
    )
    val_loader = DataLoader(
        val_ds, 
        batch_size=args.batch_size, 
        shuffle=False, 
        drop_last=False,
        num_workers=4,
        pin_memory=True if device.type == 'cuda' else False
    )
    
    # Create model
    log("\nInitializing MoCA model (3 channels with CLS token)...")
    model = MoCA(
        seq_len=288,
        n_channels=3,
        patch_len=args.patch_len,
        d_model=args.d_model,
        dec_dim=args.dec_dim,
        enc_layers=args.enc_layers,
        dec_layers=args.dec_layers,
        n_heads=args.n_heads,
        dec_heads=args.dec_heads,
        mask_ratio=args.mask_ratio,
        dropout=0.1,
        use_cls_token=args.use_cls_token
    ).to(device)
    
    log(f"MoCA Architecture:")
    log(f"  Sequence length: 288 -> {model.seq_len_used}")
    log(f"  Number of channels: {model.n_channels} (CGM, HR, Stress)")
    log(f"  CLS token: {model.use_cls_token}")
    log(f"  Patch length: {model.patch_len}")
    log(f"  Number of patches per channel: {model.n_patches}")
    log(f"  Total tokens: {model.n_tokens} {'+ 1 (CLS)' if model.use_cls_token else ''}")
    log(f"  Encoder dim: {model.d_model}, Decoder dim: {args.dec_dim}")
    
    n_params = sum(p.numel() for p in model.parameters())
    log(f"Total parameters: {n_params:,} ({n_params / 1e6:.2f}M)")
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=args.lr, 
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95)
    )

    # Resume from checkpoint
    start_epoch = 0
    best_val_loss = float('inf')
    if args.resume:
        log(f"\n{'='*70}")
        log(f"Resuming from checkpoint: {args.resume}")
        log(f"{'='*70}")
        
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_loss = checkpoint['val_loss']
        
        log(f"Resumed from epoch {checkpoint['epoch']}")
        log(f"Best validation loss: {best_val_loss:.6e}")
        log(f"Continuing from epoch {start_epoch} to {args.epochs}")
        log(f"{'='*70}\n")
    
    # Training loop
    print(f"\nStart training for {args.epochs} epochs")
    print(f"Strategy: Linear Warmup ({args.warmup_epochs} eps) -> Cosine Decay")
    print(f"Mask ratio: {args.mask_ratio}")
    print(f"Masking strategy: Cross-modality (MoCA)")
    print(f"Loss type: {args.loss_type}")
    if args.loss_type == 'weighted':
        print(f"Visible weight: {args.visible_weight}")
    print(f"Channels: 3 (CGM, Heart Rate, Stress)")
    print(f"CLS Token: {'Enabled' if args.use_cls_token else 'Disabled'}")
    
    patience_counter = 0
    
    import time
    start_time = time.time()
    
    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.time()
        
        # Adjust learning rate
        lr = adjust_learning_rate(optimizer, epoch, args)
        
        # Debug mode
        debug_now = args.debug and (epoch % args.debug_every == 0)
        
        # Train & validate
        train_loss = train_epoch(
            model, train_loader, optimizer, device, 
            loss_type=args.loss_type,
            visible_weight=args.visible_weight,
            debug=debug_now, debug_batches=args.debug_batches
        )
        val_loss = validate(
            model, val_loader, device,
            loss_type=args.loss_type,
            visible_weight=args.visible_weight,
            debug=debug_now, debug_batches=args.debug_batches
        )
        
        epoch_time = time.time() - epoch_start
        elapsed_time = time.time() - start_time
        
        # Save best model & early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            
            ckpt_path = save_dir / args.model_name
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'train_loss': train_loss,
                'args': args,
            }, ckpt_path)
            
            log(f"Epoch {epoch+1:3d}/{args.epochs} | "
                  f"LR: {lr:.6f} | "
                  f"Train: {train_loss:.6e} | "
                  f"Val: {val_loss:.6e} | "
                  f"Time: {epoch_time:.1f}s | "
                  f"Elapsed: {elapsed_time/60:.1f}min | "
                  f"★ Best")
        else:
            patience_counter += 1
            
            # Estimate remaining time
            avg_time_per_epoch = elapsed_time / (epoch - start_epoch + 1)
            remaining_epochs = args.epochs - (epoch + 1)
            eta_minutes = (avg_time_per_epoch * remaining_epochs) / 60
            
            log(f"Epoch {epoch+1:3d}/{args.epochs} | "
                  f"LR: {lr:.6f} | "
                  f"Train: {train_loss:.6e} | "
                  f"Val: {val_loss:.6e} | "
                  f"Time: {epoch_time:.1f}s | "
                  f"Patience: {patience_counter}/{args.patience} | "
                  f"ETA: {eta_minutes:.1f}min")
            
            if patience_counter >= args.patience:
                total_time = time.time() - start_time
                log(f"\n{'='*70}")
                log(f"Early stopping triggered at epoch {epoch+1}!")
                log(f"Total training time: {total_time/60:.1f} minutes ({total_time/3600:.2f} hours)")
                log(f"Best validation loss: {best_val_loss:.6e}")
                log(f"{'='*70}")
                break
        
        # Save periodic checkpoint
        if args.save_every > 0 and (epoch + 1) % args.save_every == 0:
            periodic_ckpt = save_dir / f'moca_3ch_epoch{epoch+1}.pth'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'train_loss': train_loss,
                'best_val_loss': best_val_loss,
                'args': args,
            }, periodic_ckpt)
            log(f"  → Saved periodic checkpoint: {periodic_ckpt.name}")
    
    # Training complete
    total_time = time.time() - start_time
    log(f"\n{'='*70}")
    log(f"Training complete!")
    log(f"Total time: {total_time/60:.1f} minutes ({total_time/3600:.2f} hours)")
    log(f"Best validation loss: {best_val_loss:.6e}")
    log(f"Model saved to: {save_dir / args.model_name}")
    log(f"{'='*70}")
