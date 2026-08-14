import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim, init_len=1024, base=10000):
        super().__init__()
        assert head_dim % 2 == 0, "head_dim must be even for RoPE"
        inv_freq = 1.0 / (base ** (2*torch.arange(0, head_dim//2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.build_cache(init_len)

    def build_cache(self, seq_len):
        # [0, 1, 2, ..., seq_len]
        t = torch.arange(seq_len, device=self.inv_freq.device).float()
        # [0*theta1, 1*theta2, ..., ]
        freqs = torch.outer(t, self.inv_freq)
        # [0*theta1, 1*theta2, ..., 0*theta1, 1*theta2, ...]
        emb = torch.cat([freqs, freqs], dim=-1)
        # C matrix: (1 x 1 x T_cache x d_kq)
        self.register_buffer("cos_cached", emb.cos()[None, None], persistent=False)
        # S matrix: (1 x 1 x T_cache x d_kq)
        self.register_buffer("sin_cached", emb.sin()[None, None], persistent=False)
        # can reference these as self.cos_cached and self.sin_cached
        # just don't want to save them with the model so made this way

    def forward(self, q, k):
        ###########
        # Q1
        ###########
        # q: (B x H x T_seq x d_kq)
        # k: (B x H x T_seq x d_kq)

        # print(f'q shape: {q.shape}')
        # print(f'cos_cashed shape: {self.cos_cached.shape}')

        # print(f'q: {q[0, 0, 0, :3]}')
        seq_len = int(q.shape[2])
        # (B x H x T_cache x d_kq)
        trunc_C = self.cos_cached[:, :, :seq_len, :]
        trunc_S = self.sin_cached[:, :, :seq_len, :]
        # print(f'truns_c shape: {trunc_C.shape}')
        # print(f'trunc_s shape: {trunc_S.shape}')
        # print(f'trunc_C: {trunc_C[0, 0, 0, :3]}')

        half_len_qk = q.shape[3] // 2

        stack_q = torch.cat((-q[:, :, :, half_len_qk:], q[:, :, :, :half_len_qk]), dim=3)
        # print(f'stack_q shape: {stack_q.shape}')
        # (B x H x T_seq x d_kq) * (B x H x T_seq x d_kq) + (B x H x T_seq x d_kq) * 
        A_q = trunc_C * q + trunc_S * stack_q
        # print(f'trunc_C * q: {trunc_C[0, 0, 0, :3] * q[0, 0, 0, :3]}')

        stack_k = torch.cat((-k[:, :, :, half_len_qk:], k[:, :, :, :half_len_qk]), dim=3)
        A_k = trunc_C * k + trunc_S * stack_k 

        return A_q, A_k



###########
# Q2
###########
class CausalSelfAttention(nn.Module):
    def __init__(self, dim, n_heads, rope, n_groups):
        super().__init__()
        self.n_heads  = n_heads
        self.n_groups = n_groups
        self.head_dim = dim // n_heads 

        self.qkv  = nn.Linear(dim, self.head_dim * (self.n_heads + 2 * self.n_groups), bias=False)

        # self.out(scaled dot product output) -> output
        # self.out( (B, T, H * d_head)) -> (B, T, d) 
        # linear always operates on the last dim and treats all earlier dims as batch like dims to preserve
        self.out = nn.Linear(self.n_heads * self.head_dim, dim, bias=False)
        
        self.rope = rope # positional encoding
        self.qnorm = nn.RMSNorm(self.head_dim)
        self.knorm = nn.RMSNorm(self.head_dim)
        
        
    def forward(self, x):

        # (batch, seqlen, embedded dim)
        B, T, C = x.shape
        # print(f'x shape: {x.shape}')
        
        # TODO: apply qkv and split, reshape to (B, H or G, T, head_dim)
        # W_qkv x X -> Z
        # (d, d_head*(H + 2G)) x (B x seqlen x d) -> (B, T, d_head*(H + 2G))
        z = self.qkv(x)
        # print(f'z shape: {z.shape}')

        # Q: (B, T, d_head * H), K: (B, T, d_head * G), V: (B, T, d_head * G)
        Q, K, V = torch.split(z, [self.head_dim*self.n_heads, self.head_dim*self.n_groups, self.head_dim*self.n_groups], dim=-1)
        # print(f'Q shape: {Q.shape}')
        # print(f'K shape: {K.shape}')
        # print(f'V shape: {V.shape}')

        expanded_Q = Q.view(B, T, self.n_heads, self.head_dim)
        expanded_Q = expanded_Q.transpose(1, 2) # (B, H, T, d_head)

        expanded_K = K.view(B, T, self.n_groups, self.head_dim)
        expanded_K = expanded_K.transpose(1, 2) # (B, G, T, d_head)

        expanded_V = V.view(B, T, self.n_groups, self.head_dim)
        expanded_V = expanded_V.transpose(1, 2) # (B, G, T, d_head)

        # print(f'expanded_Q: {expanded_Q.shape}')
        # print(f'expanded_K: {expanded_K.shape}')
        # print(f'expanded_V: {expanded_V.shape}')


        # TODO: apply RoPE then Norm to QK
        # expecting  q: (B x H x T_seq x d_kq),  k: (B x H x T_seq x d_kq) so looks good
        rope_Q, rope_K = self.rope(expanded_Q, expanded_K)

        norm_Q = self.qnorm(rope_Q)
        norm_K = self.knorm(rope_K)

        # TODO: apply scaled_dot_product_attention with enable_gqa=True
        # (B, H, T, d_head)
        # print(f'norm_Q shape: {norm_Q.shape}')
        # print(f'norm_K shape: {norm_K.shape}')
        # print(f'expanded_V shape: {expanded_V.shape}')

        # (B, H, T, d_head)
        attn = F.scaled_dot_product_attention(norm_Q, norm_K, expanded_V, enable_gqa=True, is_causal=True)
        # print(f'attn shape: {attn.shape}')

        attn = attn.transpose(1, 2).contiguous() # Liam expected: # (B, T, H, d_head)
        # print(f'attn transpose shape: {attn.shape}')
        attn = attn.view(B, T, self.n_heads * self.head_dim) # (B, T, H * d_head)
        # print(f'attn view shape: {attn.shape}')

        # TODO: reshape and project output
        out = self.out(attn)

        return out.contiguous()


###########
# Q3
###########
class FeedForwardBlock(nn.Module):
    def __init__(self, dim, bottleneck_factor=2):
        super().__init__()
        self.dr = dim * bottleneck_factor
        self.w12 = nn.Linear(dim, 2 * self.dr, bias=False)
        self.out = nn.Linear(self.dr, dim, bias=False)

    def forward(self, x):
        # x: (B, T, d)

        # (B, T, 2 * dr)
        xw12 = self.w12(x)

        # Liam expected: (B, T, dr)
        xw1 = xw12[:, :, :self.dr]
        xw2 = xw12[:, :, self.dr:]

        ffn = (xw1 * F.silu(xw2))
        # (B, T, d)
        out = self.out(ffn) 
        return out



class TransformerBlock(nn.Module):
    def __init__(self, dim, n_heads, rope, bottleneck_factor=2, n_groups=2):
        super().__init__()
        # dim is embedding vector size
        # init normalizing layer
        self.ln1  = nn.RMSNorm(dim)
        self.ln2  = nn.RMSNorm(dim)
        self.attn = CausalSelfAttention(dim, n_heads, rope, n_groups)
        self.ffn  = FeedForwardBlock(dim, bottleneck_factor)

    def forward(self, x):
        x = x + self.attn(self.ln1(x)) # with residuals
        x = x + self.ffn(self.ln2(x)) # with residuals
        return x


class TransformerLM(nn.Module):
    def __init__(self, vocab_size, dim=704, depth=12, n_heads=8, max_len=1024):
        super().__init__()
        # init word embeddings (maps integers IDs to dense embeddings that represent words), randomly init
        self.tok_emb = nn.Embedding(vocab_size, dim)
        # positional encoding TODO have a hard time understanding this.
        rope = RotaryEmbedding(dim // n_heads, init_len=max_len) 
        # init normalize funcs, init attn head,
        self.blocks = nn.ModuleList(
            [TransformerBlock(dim, n_heads, rope) for _ in range(depth)]
        )
        # normalizing layer 
        self.ln_f = nn.RMSNorm(dim)
        
        self.init_weights()
        # fills tensor with random ravlues drawn from a normal guassian distribution.
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

    def init_weights(self):
        for name, module in self.named_modules():
            if "out" in name:
                # Depth scaling 
                nn.init.normal_(module.weight, mean=0.0, std=0.02/math.sqrt(len(self.blocks)))
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.RMSNorm):
                nn.init.ones_(module.weight)

    def forward(self, idx):
        x = self.tok_emb(idx)
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_f(x)
        return F.linear(x, self.tok_emb.weight)

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=50, temp=1.0, top_p=0.9, max_context=1024):
        for _ in range(max_new_tokens):
            # self runs forward 
            logits = self(idx[:, -max_context:])[:, -1, :] / temp
            # probs accross whole vocab?
            probs  = torch.softmax(logits, dim=-1)

            ###########
            # Q4
            ###########
            #TODO
            sorted_probs, sorted_idxs = torch.sort(probs, descending=True, dim=-1)
            cuml_probs = torch.cumsum(sorted_probs, dim=-1)

            # mask out all the probs above top_p (we need to remove these)
            mask = cuml_probs > top_p

            mask[:, 1:] = mask[:, :-1].clone()
            mask[:, 0] = False

            sorted_probs[mask] = 0.0

            # renormalize for probabilites for multinomial 
            sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)

            # sample given weights
            sampled_idx = torch.multinomial(sorted_probs, num_samples=1)

            next_token = torch.gather(sorted_idxs, -1, sampled_idx)

            # append word to the sentence (autoregression)
            idx = torch.cat([idx, next_token], dim=1)

        return idx


if __name__=="__main__":

    # Quick unit test to see if RoPE actually only cares about relative position
    # Also checks if the cache automatically expands
    dim = 128
    rope = RotaryEmbedding(head_dim=dim, init_len=64)
 
    q_vec = torch.randn(1, 1, 1, dim)
    k_vec = torch.randn(1, 1, 1, dim)

    def rotated_dot(q_pos, k_pos):
        q_seq = torch.zeros(1, 1, q_pos + 1, dim)
        k_seq = torch.zeros(1, 1, k_pos + 1, dim)
        q_seq[..., q_pos, :] = q_vec
        k_seq[..., k_pos, :] = k_vec
        q_r, _ = rope(q_seq, q_seq)
        _, k_r = rope(k_seq, k_seq)
        return (q_r[..., q_pos, :] * k_r[..., k_pos, :]).sum()

    dot_0_3 = rotated_dot(0, 3)   # relative offset = 3
    dot_2_5 = rotated_dot(52, 55)   # relative offset = 3
    assert torch.isclose(dot_0_3, dot_2_5, atol=1e-5), (
        f"RoPE inner products differ for same relative offset: "
        f"{dot_0_3.item():.6f} vs {dot_2_5.item():.6f}"
    )