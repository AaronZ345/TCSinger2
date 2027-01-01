import glob
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from ldm.models.autoencoder1d import AutoencoderKL as SingingVAE, Normalize, nonlinearity
from ldm.modules.distributions.distributions import DiagonalGaussianDistribution
from ldm.util import instantiate_from_config


class AutoencoderKL(SingingVAE):
    contrastive_checkpoint_prefixes = (
        "encoder.", "decoder.", "quant_conv.", "post_quant_conv.", "dur_predictor.",
        "note_encoder.", "ph_encoder.", "speech_encoder.", "speech_quant_conv.",
        "ph_embed.", "midi_embed.", "ph_conv.", "midi_conv.", "txt_proj.",
        "cross_attn.", "text_latent_proj.")

    @staticmethod
    def resolve_checkpoint(path):
        if glob.has_magic(path):
            matches = [p for p in glob.glob(path) if os.path.isfile(p)]
            if not matches:
                raise FileNotFoundError(f"No checkpoint matches {path}")
            return max(matches, key=lambda p: (os.path.getmtime(p), p))
        return path

    @classmethod
    def validate_checkpoint(cls, missing_keys, prefix=""):
        required = tuple(prefix + key for key in cls.contrastive_checkpoint_prefixes)
        if any(key.startswith(required) for key in missing_keys):
            raise ValueError("Incomplete Custom Audio Encoder checkpoint")

    def __init__(self, embed_dim, ddconfig, lossconfig, ckpt_path=None,
                 ignore_keys=(), image_key="image", monitor=None,
                 contrastive_temp=0.07, contrastive_weight=1.0,
                 text_encoder_config=None, text_feature_dim=1024,
                 require_contrastive_checkpoint=False):
        super().__init__(embed_dim, ddconfig, lossconfig, image_key=image_key, monitor=monitor)
        for module in (self.dur_predictor, self.note_encoder, self.ph_encoder):
            module.requires_grad_(False)
        self.contrastive_temp = contrastive_temp
        self.contrastive_weight = contrastive_weight
        self.downsample_rate = 2 ** len(ddconfig["down_layers"])
        hidden = ddconfig["hidden_size"]
        self.ph_embed = nn.Embedding(476, hidden)
        self.midi_embed = nn.Embedding(100, hidden)
        self.ph_conv = nn.Conv1d(hidden, hidden, 3, padding=1)
        self.midi_conv = nn.Conv1d(hidden, hidden, 3, padding=1)
        self.speech_encoder = Encoder1D(**ddconfig)
        self.speech_quant_conv = nn.Conv1d(2 * ddconfig["z_channels"], 2 * embed_dim, 1)
        self.text_encoder = instantiate_from_config(text_encoder_config) if text_encoder_config else None
        if self.text_encoder is not None:
            self.text_encoder.eval().requires_grad_(False)
            text_feature_dim = self.text_encoder.embed_dim
        self.txt_proj = nn.Linear(text_feature_dim, hidden, bias=False)
        self.cross_attn = nn.MultiheadAttention(hidden, num_heads=8, batch_first=True)
        self.text_latent_proj = nn.Conv1d(hidden, embed_dim, 1)
        if require_contrastive_checkpoint and not ckpt_path:
            raise ValueError("A Custom Audio Encoder checkpoint is required")
        if ckpt_path:
            self.init_from_ckpt(ckpt_path, ignore_keys, require_contrastive_checkpoint)

    def init_from_ckpt(self, path, ignore_keys=(), require_contrastive=False):
        checkpoint = torch.load(self.resolve_checkpoint(path), map_location="cpu")
        state = checkpoint.get("state_dict", checkpoint)
        state = {k: v for k, v in state.items() if not any(k.startswith(i) for i in ignore_keys)}
        incompatible = self.load_state_dict(state, strict=False)
        if require_contrastive:
            self.validate_checkpoint(incompatible.missing_keys)

    def encode_speech(self, x):
        return DiagonalGaussianDistribution(self.speech_quant_conv(self.speech_encoder(x)))

    def encode_text_score(self, ph, midi, text, text_mask=None):
        if ph.ndim == 3:
            ph = ph.squeeze(1)
            midi = midi.squeeze(1)
        if not torch.is_tensor(text):
            if self.text_encoder is None:
                raise ValueError("Text features or a text encoder are required")
            text, text_mask = self.text_encoder.encode_text(text)
        h = self.ph_conv(self.ph_embed(ph.long()).transpose(1, 2))
        h = h + self.midi_conv(self.midi_embed(midi.long()).transpose(1, 2))
        query = h.transpose(1, 2)
        text = self.txt_proj(text)
        cross, _ = self.cross_attn(query, text, text,
                                   key_padding_mask=None if text_mask is None else ~text_mask.bool(),
                                   need_weights=False)
        h = self.text_latent_proj(h + cross.transpose(1, 2))
        if h.shape[-1] < self.downsample_rate:
            h = F.pad(h, (0, self.downsample_rate - h.shape[-1]))
        return F.avg_pool1d(h, self.downsample_rate)

    def encode_prompt(self, acoustic, text, text_mask=None):
        prompt = acoustic["prompt"]
        kinds = acoustic.get("prompt_type", ["singing"] * prompt.shape[0])
        if isinstance(kinds, str):
            kinds = [kinds] * prompt.shape[0]
        if len(kinds) != prompt.shape[0]:
            raise ValueError("prompt_type must have one entry per sample")
        out = {}
        for kind in set(kinds):
            indices = [i for i, value in enumerate(kinds) if value == kind]
            index = torch.tensor(indices, device=prompt.device)
            if kind == "singing":
                z = self.encode(prompt[index]).mode()
            elif kind == "speech":
                z = self.encode_speech(prompt[index]).mode()
            elif kind == "text":
                z = self.encode_text_score(acoustic["ph"][index], acoustic["midi"][index],
                                           text[index], None if text_mask is None else text_mask[index])
            elif kind == "none":
                z = prompt.new_zeros(len(indices), self.embed_dim,
                                     max(1, prompt.shape[-1] // self.downsample_rate))
            else:
                raise ValueError(f"Unknown prompt_type: {kind}")
            out.update(zip(indices, z.unbind(0)))
        length = max(z.shape[-1] for z in out.values())
        return torch.stack([F.pad(out[i], (0, length - out[i].shape[-1])) for i in range(len(kinds))])

    def _pool(self, latent, lengths=None):
        if lengths is None:
            return F.normalize(latent.mean(dim=-1), dim=-1)
        lengths = (lengths.to(latent.device) // self.downsample_rate).clamp(1, latent.shape[-1])
        mask = torch.arange(latent.shape[-1], device=latent.device)[None, :] < lengths[:, None]
        return F.normalize((latent * mask[:, None]).sum(dim=-1) / lengths[:, None], dim=-1)

    def _directional_loss(self, left, right, ids, negatives=None):
        similarity = left @ right.T / self.contrastive_temp
        batch_size = similarity.shape[0]
        targets = torch.arange(batch_size, device=similarity.device)
        if ids is not None:
            duplicate = torch.as_tensor([[a == b for b in ids] for a in ids], device=similarity.device)
            duplicate.fill_diagonal_(False)
            similarity = similarity.masked_fill(duplicate, float("-inf"))
        if negatives is not None:
            values, mask = negatives
            scores = torch.einsum("bd,bnd->bn", left, values) / self.contrastive_temp
            similarity = torch.cat([similarity, scores.masked_fill(~mask, float("-inf"))], dim=1)
        return F.cross_entropy(similarity, targets)

    def _pair_loss(self, left, right, ids, left_neg=None, right_neg=None):
        return (self._directional_loss(left, right, ids, right_neg) +
                self._directional_loss(right, left, ids, left_neg)) / 2

    def _negative_embeddings(self, batch, key, encode):
        values, mask = batch.get(key), batch.get(key + "_mask")
        if values is None or values.shape[1] == 0 or not mask.any():
            return None
        flat = values[mask]
        lengths = batch[key + "_lengths"][mask]
        latents = encode(flat).mode()
        pooled = self._pool(latents, lengths)
        features = pooled.new_zeros(*mask.shape, pooled.shape[-1])
        features[mask] = pooled
        return features, mask

    def contrastive_loss(self, batch, posterior):
        sing = self._pool(posterior.mode(), batch.get("singing_lengths"))
        speech = self._pool(self.encode_speech(batch["spec_speech"]).mode(), batch.get("speech_lengths"))
        text = self._pool(self.encode_text_score(batch["ph_array"], batch["pitch_array"], batch["caption"]),
                          batch.get("singing_lengths"))
        ids = batch.get("item_name")
        sing_neg = self._negative_embeddings(batch, "neg_singing", self.encode)
        speech_neg = self._negative_embeddings(batch, "neg_speech", self.encode_speech)
        return (self._pair_loss(sing, speech, ids, sing_neg, speech_neg) +
                self._pair_loss(speech, text, ids, speech_neg) +
                self._pair_loss(sing, text, ids, sing_neg)) / 3

    def get_input(self, batch, k):
        return [batch[k].float(), batch["f0"].float()]

    def _step(self, batch, optimizer_idx, split):
        x, _ = self.get_input(batch, self.image_key)
        reconstruction, posterior = self(x)
        loss, metrics = self.loss(x, reconstruction, posterior, optimizer_idx, self.global_step,
                                  last_layer=self.get_last_layer(), split=split)
        if optimizer_idx == 0:
            contrastive = self.contrastive_loss(batch, posterior)
            loss = loss + self.contrastive_weight * contrastive
            metrics[f"{split}/loss_contrastive"] = contrastive.detach()
            metrics[f"{split}/loss"] = loss.detach()
        return loss, metrics

    def training_step(self, batch, batch_idx, optimizer_idx):
        loss, metrics = self._step(batch, optimizer_idx, "train")
        self.log_dict(metrics, on_step=True, on_epoch=False)
        return loss

    def validation_step(self, batch, batch_idx):
        _, first = self._step(batch, 0, "val")
        _, second = self._step(batch, 1, "val")
        self.log_dict({**first, **second}, on_step=False, on_epoch=True)
        return first

    def configure_optimizers(self):
        modules = (self.encoder, self.decoder, self.quant_conv, self.post_quant_conv,
                   self.speech_encoder, self.speech_quant_conv, self.ph_embed, self.midi_embed,
                   self.ph_conv, self.midi_conv, self.txt_proj, self.cross_attn, self.text_latent_proj)
        generator = torch.optim.Adam([p for module in modules for p in module.parameters()],
                                     lr=self.learning_rate, betas=(0.9, 0.999))
        discriminator = torch.optim.Adam(self.loss.discriminator.parameters(),
                                         lr=self.learning_rate, betas=(0.9, 0.999))
        return [generator, discriminator], []


class ResnetBlock1D(nn.Module):
    def __init__(self, *, in_channels, out_channels=None, conv_shortcut=False,
                 dropout, temb_channels=512,kernel_size = 3):
        super().__init__()
        self.in_channels = in_channels
        out_channels = in_channels if out_channels is None else out_channels
        self.out_channels = out_channels
        self.use_conv_shortcut = conv_shortcut

        self.norm1 = Normalize(in_channels)
        self.conv1 = torch.nn.Conv1d(in_channels,
                                     out_channels,
                                     kernel_size=kernel_size,
                                     stride=1,
                                     padding=kernel_size//2)
        if temb_channels > 0:
            self.temb_proj = torch.nn.Linear(temb_channels,
                                             out_channels)
        self.norm2 = Normalize(out_channels)
        self.dropout = torch.nn.Dropout(dropout)
        self.conv2 = torch.nn.Conv1d(out_channels,
                                     out_channels,
                                     kernel_size=kernel_size,
                                     stride=1,
                                     padding=kernel_size//2)
        if self.in_channels != self.out_channels:
            if self.use_conv_shortcut:
                self.conv_shortcut = torch.nn.Conv1d(in_channels,
                                                     out_channels,
                                                     kernel_size=kernel_size,
                                                     stride=1,
                                                     padding=kernel_size//2)
            else:
                self.nin_shortcut = torch.nn.Conv1d(in_channels,
                                                    out_channels,
                                                    kernel_size=1,
                                                    stride=1,
                                                    padding=0)

    def forward(self, x, temb):
        h = x
        h = self.norm1(h)
        h = nonlinearity(h)
        h = self.conv1(h)

        if temb is not None:
            h = h + self.temb_proj(nonlinearity(temb))[:,:,None,None]

        h = self.norm2(h)
        h = nonlinearity(h)
        h = self.dropout(h)
        h = self.conv2(h)

        if self.in_channels != self.out_channels:
            if self.use_conv_shortcut:
                x = self.conv_shortcut(x)
            else:
                x = self.nin_shortcut(x)

        return x+h

class AttnBlock1D(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.in_channels = in_channels

        self.norm = Normalize(in_channels)
        self.q = torch.nn.Conv1d(in_channels,
                                 in_channels,
                                 kernel_size=1)
        self.k = torch.nn.Conv1d(in_channels,
                                 in_channels,
                                 kernel_size=1)
        self.v = torch.nn.Conv1d(in_channels,
                                 in_channels,
                                 kernel_size=1)
        self.proj_out = torch.nn.Conv1d(in_channels,
                                        in_channels,
                                        kernel_size=1)


    def forward(self, x):
        h_ = x
        h_ = self.norm(h_)
        q = self.q(h_)
        k = self.k(h_)
        v = self.v(h_)

        # compute attention
        b,t,c = q.shape
        q = q.permute(0,2,1)   # b,t,c   
        w_ = torch.bmm(q,k)     # b,t,t   w[b,i,j]=sum_c q[b,i,c]k[b,c,j]
        # if still 2d attn (q:b,hw,c ,k:b,c,hw -> w_:b,hw,hw)
        w_ = w_ * (int(t)**(-0.5))
        w_ = torch.nn.functional.softmax(w_, dim=2)

        # attend to values
        w_ = w_.permute(0,2,1)   # b,t,t (first t of k, second of q)
        h_ = torch.bmm(v,w_)     # b,c,t (t of q) h_[b,c,j] = sum_i v[b,c,i] w_[b,i,j]

        h_ = self.proj_out(h_)

        return x+h_

class Upsample1D(nn.Module):
    def __init__(self, in_channels, with_conv):
        super().__init__()
        self.with_conv = with_conv
        if self.with_conv:
            self.conv = torch.nn.Conv1d(in_channels,
                                        in_channels,
                                        kernel_size=3,
                                        stride=1,
                                        padding=1)

    def forward(self, x):
        x = torch.nn.functional.interpolate(x, scale_factor=2.0, mode="nearest") # support 3D tensor(B,C,T)
        if self.with_conv:
            x = self.conv(x)
        return x


class Downsample1D(nn.Module):
    def __init__(self, in_channels, with_conv):
        super().__init__()
        self.with_conv = with_conv
        if self.with_conv:
            # no asymmetric padding in torch conv, must do it ourselves
            self.conv = torch.nn.Conv1d(in_channels,
                                        in_channels,
                                        kernel_size=3,
                                        stride=2,
                                        padding=0)

    def forward(self, x):
        if self.with_conv:
            pad = (0,1)
            x = torch.nn.functional.pad(x, pad, mode="constant", value=0)
            x = self.conv(x)
        else:
            x = torch.nn.functional.avg_pool1d(x, kernel_size=2, stride=2)
        return x

class Encoder1D(nn.Module):
    def __init__(self, *, ch, out_ch, ch_mult=(1,2,4,8), num_res_blocks,
                 attn_layers = [],down_layers = [], dropout=0.0, resamp_with_conv=True, in_channels,
                 z_channels, double_z=True,kernel_size=3, **ignore_kwargs):
        """ out_ch is only used in decoder,not used here
        """
        super().__init__()
        self.ch = ch
        self.temb_ch = 0
        self.num_layers = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.in_channels = in_channels
        print(f"downsample rates is {2**len(down_layers)}")
        self.down_layers = down_layers
        self.attn_layers = attn_layers
        self.conv_in = torch.nn.Conv1d(in_channels,
                                       self.ch,
                                       kernel_size=kernel_size,
                                       stride=1,
                                       padding=kernel_size//2)

        in_ch_mult = (1,)+tuple(ch_mult)
        self.in_ch_mult = in_ch_mult
        # downsampling
        self.down = nn.ModuleList()
        for i_level in range(self.num_layers):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_in = ch*in_ch_mult[i_level]
            block_out = ch*ch_mult[i_level]
            for i_block in range(self.num_res_blocks + 1):
                block.append(ResnetBlock1D(in_channels=block_in,
                                         out_channels=block_out,
                                         temb_channels=self.temb_ch,
                                         dropout=dropout,
                                         kernel_size=kernel_size))
                block_in = block_out
                if i_level in attn_layers:
                    print(f"add attn in encoder layer:{i_level}")
                    attn.append(AttnBlock1D(block_in))
            down = nn.Module()
            down.block = block
            down.attn = attn
            if i_level in down_layers:
                print(f"add downsample in layer:{i_level}")
                down.downsample = Downsample1D(block_in, resamp_with_conv)
            self.down.append(down)

        # middle
        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock1D(in_channels=block_in,
                                       out_channels=block_in,
                                       temb_channels=self.temb_ch,
                                       dropout=dropout,
                                       kernel_size=kernel_size)
        self.mid.attn_1 = AttnBlock1D(block_in)
        self.mid.block_2 = ResnetBlock1D(in_channels=block_in,
                                       out_channels=block_in,
                                       temb_channels=self.temb_ch,
                                       dropout=dropout,
                                       kernel_size=kernel_size)

        # end
        self.norm_out = Normalize(block_in)# GroupNorm
        self.conv_out = torch.nn.Conv1d(block_in,
                                        2*z_channels if double_z else z_channels,
                                        kernel_size=kernel_size,
                                        stride=1,
                                        padding=kernel_size//2)

    def forward(self, x):
        # timestep embedding
        temb = None

        # downsampling
        hs = [self.conv_in(x)]
        for i_level in range(self.num_layers):
            for i_block in range(self.num_res_blocks + 1):
                h = self.down[i_level].block[i_block](hs[-1], temb)
                if len(self.down[i_level].attn) > 0:
                    h = self.down[i_level].attn[i_block](h)
                hs.append(h)
            if i_level in self.down_layers:
                hs.append(self.down[i_level].downsample(hs[-1]))

        # middle
        h = hs[-1]
        h = self.mid.block_1(h, temb)
        h = self.mid.attn_1(h)
        h = self.mid.block_2(h, temb)

        # end
        h = self.norm_out(h)
        h = nonlinearity(h)
        h = self.conv_out(h)
        return h
    
class Decoder1D(nn.Module):
    def __init__(self, *, ch, out_ch, ch_mult=(1,2,4,8), num_res_blocks,
                 attn_layers = [],down_layers = [], dropout=0.0,kernel_size=3, resamp_with_conv=True, in_channels,
                z_channels, give_pre_end=False, tanh_out=False, **ignorekwargs):
        super().__init__()
        self.ch = ch
        self.temb_ch = 0
        self.num_layers = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.in_channels = in_channels
        self.give_pre_end = give_pre_end
        self.tanh_out = tanh_out
        # self.down_layers = [i+1 for i in down_layers] # each downlayer add one
        self.down_layers = down_layers
        print(f"upsample rates is {2**len(down_layers)}")
        
        # 计算解码器中的上采样层索引
        self.up_layers = [self.num_layers - 1 - i for i in self.down_layers]
        print(f"Upsample will be performed at layers: {self.up_layers}")
        
        # compute in_ch_mult, block_in and curr_res at lowest res
        in_ch_mult = (1,)+tuple(ch_mult)
        block_in = ch*ch_mult[self.num_layers-1]


        # z to block_in
        self.conv_in = torch.nn.Conv1d(z_channels,
                                       block_in,
                                       kernel_size=kernel_size,
                                       stride=1,
                                       padding=kernel_size//2)

        # middle
        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock1D(in_channels=block_in,
                                       out_channels=block_in,
                                       temb_channels=self.temb_ch,
                                       dropout=dropout)
        self.mid.attn_1 = AttnBlock1D(block_in)
        self.mid.block_2 = ResnetBlock1D(in_channels=block_in,
                                       out_channels=block_in,
                                       temb_channels=self.temb_ch,
                                       dropout=dropout)

        # upsampling
        self.up = nn.ModuleList()
        for i_level in reversed(range(self.num_layers)):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_out = ch*ch_mult[i_level]
            for i_block in range(self.num_res_blocks + 1):
                block.append(ResnetBlock1D(in_channels=block_in,
                                         out_channels=block_out,
                                         temb_channels=self.temb_ch,
                                         dropout=dropout))
                block_in = block_out
                if i_level in attn_layers:
                    print(f"add attn in decoder layer:{i_level}")
                    attn.append(AttnBlock1D(block_in))
            up = nn.Module()
            up.block = block
            up.attn = attn
            if i_level in self.up_layers:
                print(f"add upsample in layer:{i_level}")
                up.upsample = Upsample1D(block_in, resamp_with_conv)
            self.up.insert(0, up) # prepend to get consistent order

        # end
        self.norm_out = Normalize(block_in)
        self.conv_out = torch.nn.Conv1d(block_in,
                                        out_ch,
                                        kernel_size=kernel_size,
                                        stride=1,
                                        padding=kernel_size//2)

    def forward(self, z):
        #assert z.shape[1:] == self.z_shape[1:]
        self.last_z_shape = z.shape

        # timestep embedding
        temb = None

        # z to block_in
        h = self.conv_in(z)

        # middle
        h = self.mid.block_1(h, temb)
        h = self.mid.attn_1(h)
        h = self.mid.block_2(h, temb)

        # upsampling
        for i_level in reversed(range(self.num_layers)):
            # 处理残差块和注意力机制
            for i_block in range(self.num_res_blocks + 1):
                h = self.up[i_level].block[i_block](h, temb)
                if len(self.up[i_level].attn) > 0:
                    h = self.up[i_level].attn[i_block](h)
            # 在正确的层执行上采样
            if i_level in self.up_layers and hasattr(self.up[i_level], 'upsample'):
                h = self.up[i_level].upsample(h)

        # end
        if self.give_pre_end:
            return h

        h = self.norm_out(h)
        h = nonlinearity(h)
        h = self.conv_out(h)
        if self.tanh_out:
            h = torch.tanh(h)
        return h