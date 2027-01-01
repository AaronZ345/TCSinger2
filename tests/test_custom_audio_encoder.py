import os
import copy
import tempfile
import subprocess
import sys
from unittest.mock import patch
import unittest

import numpy as np
import pandas as pd
import torch
from torch import nn
from omegaconf import OmegaConf

from ldm.data.joinaudiodataset_con import JoinManifestSpecs
from ldm.data.tcsinger2_dataset import JoinManifestSpecs as SingingDataset, ph_set, DDPIndexBatchSampler
from ldm.data.joinaudiodataset_ae import JoinManifestSpecs as VAEDataset
from ldm.models.autoencoder1d_con import AutoencoderKL
from ldm.util import instantiate_from_config
with patch.object(torch, "compile", lambda fn: fn):
    from ldm.modules.diffusionmodules.tcsinger2 import MoE, Singer
    from ldm.models.diffusion.cfm1_audio import CFM
    from scripts.test_sing import initialize_model


class TextFeatures(nn.Module):
    def encode_text(self, captions):
        features = torch.arange(16, dtype=torch.float).view(1, 1, 16).repeat(len(captions), 4, 1)
        features[:, 0, 0] = torch.arange(len(captions))
        return features, torch.ones(len(captions), 4, dtype=torch.long)


class CaptionEncoder(TextFeatures):
    def encode(self, cond):
        text, mask = self.encode_text(cond["caption"])
        return {**cond, "caption": text, "caption_mask": mask}


class CustomAudioEncoderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(1)
        cfg = OmegaConf.to_container(OmegaConf.load("configs/ae_con.yaml").model.params, resolve=True)
        cfg.pop("ckpt_path")
        cfg.pop("text_encoder_config")
        cfg.update(embed_dim=4, text_feature_dim=16)
        cfg["ddconfig"].update(in_channels=8, out_ch=8, z_channels=4, ch=32, ch_mult=[1, 1, 1],
                               num_res_blocks=1, attn_layers=[], hidden_size=32, num_heads=2)
        cfg["lossconfig"]["params"].update(disc_start=0, disc_num_layers=1, disc_hidden_size=16)
        cls.cfg = cfg
        cls.model = AutoencoderKL(**cfg)
        cls.model.text_encoder = TextFeatures()
        cls.model.learning_rate = 1e-4

    def make_batch(self):
        rows = []
        for i in range(3):
            rows.append({"image": np.random.randn(8, 32).astype(np.float32),
                         "spec_speech": np.random.randn(8, 32).astype(np.float32),
                         "f0": np.ones((1, 32), dtype=np.float32),
                         "ph_array": np.ones(32, dtype=np.int64) * (i + 1),
                         "pitch_array": np.ones(32, dtype=np.int64) * (i + 50),
                         "caption": str(i), "item_name": str(i), "singing_lengths": 32, "speech_lengths": 32,
                         "neg_singing": [np.random.randn(8, 32).astype(np.float32)] * i,
                         "neg_speech": [np.random.randn(8, 32).astype(np.float32)] * (2 - i),
                         "neg_singing_lengths": [32] * i, "neg_speech_lengths": [32] * (2 - i)})
        return JoinManifestSpecs.collater(None, rows)

    def test_joint_train_validation_steps(self):
        batch = self.make_batch()
        model = self.model
        model.train()
        model.zero_grad()
        optimizers, _ = model.configure_optimizers()
        loss, metrics = model._step(batch, 0, "train")
        self.assertTrue(torch.isfinite(loss))
        self.assertIn("train/loss_contrastive", metrics)
        loss.backward()
        for module in (model.encoder, model.speech_encoder, model.text_latent_proj,
                       model.ph_embed, model.midi_embed, model.cross_attn):
            self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters()))
        optimizers[0].step()
        optimizers[1].zero_grad()
        discriminator_loss, _ = model._step(batch, 1, "train")
        self.assertTrue(torch.isfinite(discriminator_loss))
        discriminator_loss.backward()
        optimizers[1].step()
        model.eval()
        result = model.validation_step(batch, 0)
        self.assertTrue(torch.isfinite(result["val/loss_contrastive"]))

    def test_symmetric_contrastive(self):
        left = torch.nn.functional.normalize(torch.randn(3, 4), dim=1)
        right = torch.nn.functional.normalize(torch.randn(3, 4), dim=1)
        expected = torch.nn.functional.cross_entropy(left @ right.T / self.model.contrastive_temp,
                                                     torch.arange(3))
        reverse = torch.nn.functional.cross_entropy(right @ left.T / self.model.contrastive_temp,
                                                    torch.arange(3))
        actual = self.model._pair_loss(left, right, None)
        torch.testing.assert_close(actual, (expected + reverse) / 2)
        self.assertTrue(torch.isfinite(self.model._pair_loss(left, right, ["a", "a", "b"])))

    def test_prompt_routes(self):
        model = self.model.eval()
        acoustic = {"prompt": torch.randn(4, 8, 32), "ph": torch.ones(4, 1, 32, dtype=torch.long),
                    "midi": torch.ones(4, 1, 32, dtype=torch.long) * 50,
                    "prompt_type": ["singing", "speech", "text", "none"]}
        text, mask = model.text_encoder.encode_text(["a", "b", "c", "d"])
        z = model.encode_prompt(acoustic, text, mask)
        self.assertEqual(z.shape, (4, 4, 8))
        torch.testing.assert_close(z[0], model.encode(acoustic["prompt"][:1]).mode()[0])
        torch.testing.assert_close(z[1], model.encode_speech(acoustic["prompt"][1:2]).mode()[0])
        self.assertEqual(torch.count_nonzero(z[3]).item(), 0)
        singer = Singer(in_channels=4, context_dim=32, hidden_size=32, depth=1, num_heads=4,
                        multiple_of=8, max_len=64, ori_dim=16).eval()
        acoustic.update(prompt_embed=z, f0=torch.zeros(4, 1, 32), language=torch.arange(4))
        with torch.no_grad():
            output, loss, f0 = singer(torch.randn(4, 4, 8), torch.ones(4, dtype=torch.long),
                                      {"c_concat": acoustic, "c_crossattn": text, "infer": True})
        self.assertEqual(output.shape, (4, 4, 8))
        self.assertEqual(f0.shape, (4, 1, 32))
        self.assertTrue(torch.isfinite(output).all())

    def test_eval_router_deterministic(self):
        moe = MoE(32, 32, 4, 8, None).eval()
        logits = torch.randn(3, 4)
        torch.testing.assert_close(moe.gumbel_softmax(logits, 2.0, hard=True),
                                   moe.gumbel_softmax(logits, 0.3, hard=True))

    def test_manifest_speech_prompt_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "target_mel.npy")
            sung = os.path.join(tmp, "singing_mel.npy")
            spoken = os.path.join(tmp, "speech_mel.npy")
            np.save(path, np.ones((8, 32), dtype=np.float32))
            np.save(sung, np.ones((8, 32), dtype=np.float32) * 2)
            np.save(spoken, np.ones((8, 32), dtype=np.float32) * 3)
            audio = os.path.join(tmp, "target.wav")
            np.save(audio.replace(".wav", "_f0.npy"), np.ones(32, dtype=np.float32))
            row = {"mel_path": path, "audio_path": audio, "item_name": "target",
                   "ph": repr([ph_set[0]]), "ph_durs": "[0.17]", "ep_pitches": "[50]",
                   "singer": "a", "language": "Chinese", "emotion": "no", "technique": "no",
                   "duration": 0.17, "prompt_mel": repr([sung]), "speech_prompt_mel": ""}
            rows = [dict(row, item_name=f"skip{i}") for i in range(300)] + [
                dict(row, item_name="implicit"),
                dict(row, item_name="explicit", prompt_type="speech", prompt_mel=repr([spoken])),
                dict(row, item_name="typed", speech_prompt_mel=repr([spoken]))]
            pd.DataFrame(rows).to_csv(os.path.join(tmp, "manifest.tsv"), sep="\t", index=False)
            dataset = SingingDataset("train", tmp, "", mel_num=8, spec_crop_len=32, cond_drop=0)
            with patch("ldm.data.tcsinger2_dataset.random.choice",
                       lambda options: "speech" if "speech" in options else options[0]):
                implicit, explicit, typed = [dataset[i] for i in range(3)]
            self.assertEqual(implicit["prompt_type"], "singing")
            self.assertEqual(explicit["prompt_type"], "speech")
            self.assertEqual(typed["prompt_type"], "speech")
            np.testing.assert_array_equal(implicit["prompt"], np.full((8, 32), 2))
            np.testing.assert_array_equal(explicit["prompt"], np.full((8, 32), 3))
            np.testing.assert_array_equal(typed["prompt"], np.full((8, 32), 3))

    def test_distributed_batch_sampler(self):
        batches = [list(DDPIndexBatchSampler(range(8), 2, num_replicas=4, rank=rank,
                                             shuffle=False, drop_last=True)) for rank in range(4)]
        self.assertEqual(batches, [[[0, 1]], [[2, 3]], [[4, 5]], [[6, 7]]])
        for rank in range(4):
            self.assertEqual(list(DDPIndexBatchSampler([], 2, num_replicas=4, rank=rank,
                                                        shuffle=True, drop_last=True)), [])
        ragged = [list(DDPIndexBatchSampler(range(9), 2, num_replicas=2, rank=rank,
                                            shuffle=True, drop_last=False)) for rank in range(2)]
        self.assertEqual(sorted(i for rank in ragged for batch in rank for i in batch), list(range(9)))

    def test_vae_shared_crop_and_test_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sample_mel.npy")
            audio = os.path.join(tmp, "sample.wav")
            np.save(path, np.tile(np.arange(16, dtype=np.float32), (8, 1)))
            np.save(audio.replace(".wav", "_f0.npy"), np.arange(8, dtype=np.float32))
            row = {"mel_path": path, "audio_path": audio, "item_name": "duplicate",
                   "ph": repr([ph_set[0]]), "ph_durs": "[0.1]", "ep_pitches": "[50]",
                   "ep_notedurs": "[0.1]", "ep_types": "[1]"}
            pd.DataFrame([row, row]).to_csv(os.path.join(tmp, "manifest.tsv"), sep="\t", index=False)
            dataset = VAEDataset("test", tmp, mel_num=8, spec_crop_len=16)
            x, y = dataset[0], dataset[1]
            self.assertEqual([x["f_name"], y["f_name"]], ["duplicate_0", "duplicate_1"])
            np.testing.assert_array_equal(x["image"][0], x["f0"][0])
            names = SingingDataset.add_name_num(None, pd.DataFrame([row, row]))
            self.assertEqual(names["f_name"].tolist(), ["duplicate_0", "duplicate_1"])
            self.assertEqual(names["item_name"].tolist(), ["duplicate", "duplicate"])

    def test_postprocess_optional_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "data", "new"))
            rows = []
            for i in range(3):
                mel = os.path.join(tmp, str(i) + "_mel.npy")
                np.save(mel, np.ones((8, 32), dtype=np.float32))
                rows.append({"mel_path": mel, "audio_path": os.path.join(tmp, str(i) + ".wav"),
                             "item_name": str(i), "ph": repr([ph_set[0], ph_set[1]]),
                             "ph_durs": "[1, 1]" if i < 2 else "[3, -1]",
                             "ep_pitches": "[50, 51]", "ep_notedurs": "[1, 1]", "ep_types": "[1, 1]"})
            rows[0]["prompt_type"] = "text"
            pd.DataFrame(rows).to_csv(os.path.join(tmp, "data", "new", "data.tsv"), sep="\t", index=False)
            script = os.path.abspath("preprocess/postprocess.py")
            subprocess.run([sys.executable, script], cwd=tmp, check=True, capture_output=True)
            result = pd.read_csv(os.path.join(tmp, "data", "sing", "new.tsv"), sep="\t")
            self.assertEqual(result["item_name"].tolist(), [0, 1])
            self.assertEqual(result["technique"].tolist(), ["no", "no"])
            self.assertEqual(result["emotion"].tolist(), ["no", "no"])
            self.assertEqual(result["language"].tolist(), ["Chinese", "Chinese"])

    def test_latent_diffusion_and_inference_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            for date in ("2027-01-01T00-00-00", "2027-01-01T01-00-00"):
                directory = os.path.join(tmp, date + "_ae_con", "checkpoints")
                os.makedirs(directory)
                path = os.path.join(directory, "last.ckpt")
                torch.save({"state_dict": self.model.state_dict()}, path)
            glob_path = os.path.join(tmp, "*_ae_con", "checkpoints", "last.ckpt")
            self.assertEqual(AutoencoderKL.resolve_checkpoint(glob_path), path)
            cfg = OmegaConf.load("configs/tcsinger2.yaml")
            params = cfg.model.params
            params.timesteps = 10
            params.mel_dim = 4
            params.unet_config.params.update({"in_channels": 4, "ori_dim": 16, "context_dim": 32,
                                              "hidden_size": 32, "num_heads": 4, "depth": 1, "max_len": 64})
            ae = copy.deepcopy(self.cfg)
            ae.update(ckpt_path=glob_path, require_contrastive_checkpoint=True,
                      lossconfig={"target": "torch.nn.Identity"})
            params.first_stage_config.params = OmegaConf.create(ae)
            params.cond_stage_config = {"target": __name__ + ".CaptionEncoder"}
            model = instantiate_from_config(cfg.model).eval()
            self.assertIsInstance(model, CFM)
            acoustic = {"prompt": torch.randn(4, 8, 32), "ph": torch.ones(4, 1, 32, dtype=torch.long),
                        "midi": torch.full((4, 1, 32), 50, dtype=torch.long),
                        "f0": torch.zeros(4, 1, 32), "language": torch.arange(4),
                        "mel2ph": torch.ones(4, 1, 32, dtype=torch.long),
                        "prompt_type": ["singing", "speech", "text", "none"]}
            condition = {"acoustic": acoustic, "caption": ["a", "b", "c", "d"],
                         "name": ["a", "b", "c", "d"], "infer": True}
            batch = {"image": torch.randn(4, 8, 32), "caption": condition, "name": condition["name"]}
            z, raw_cond = model.get_input(batch, "image")
            self.assertEqual(z.shape, (4, 4, 8))
            z_prompt = raw_cond["acoustic"]["prompt_embed"].clone()
            cond = model.get_learned_conditioning(raw_cond)
            self.assertIs(model.prepare_prompt_condition(cond), cond)
            torch.testing.assert_close(cond["acoustic"]["prompt_embed"], z_prompt)
            result, _, f0 = model.apply_model(z, torch.ones(4, dtype=torch.long), cond)
            self.assertEqual(result.shape, z.shape)
            self.assertEqual(f0.shape, (4, 1, 32))
            self.assertTrue(torch.isfinite(result).all())
            initial = torch.randn(2, 4, 8)
            output, trajectory = model.sample(cond, batch_size=2, timesteps=3, x_latent=initial)
            self.assertEqual(output.shape, initial.shape)
            self.assertEqual(trajectory.shape[1:], initial.shape)
            output_cfg, _ = model.sample_cfg(cond, 1.5, cond, batch_size=2, timesteps=3, x_latent=initial)
            self.assertEqual(output_cfg.shape, initial.shape)
            self.assertEqual(cond["acoustic"]["ph"].shape[0], 4)
            self.assertTrue(torch.isfinite(output).all())
            test_result = model.test_step(batch, 0)
            self.assertEqual(test_result["reconstruction"].shape, (4, 8, 32))
            images = model.log_images(batch, N=2, ddim_steps=3, plot_denoise_rows=True)
            self.assertEqual(images["samples"].shape, (2, 1, 8, 32))
            self.assertNotIn("diffusion_row", images)
            self.assertNotIn("progressive_row", images)
            main_checkpoint = os.path.join(tmp, "main.ckpt")
            config_path = os.path.join(tmp, "main.yaml")
            OmegaConf.save(cfg, config_path)
            torch.save({"state_dict": model.state_dict()}, main_checkpoint)
            sampler = initialize_model(config_path, main_checkpoint, "cpu")
            self.assertTrue(hasattr(sampler.model.first_stage_model, "encode_prompt"))
            incomplete = {k: v for k, v in model.state_dict().items()
                          if not k.startswith("first_stage_model.speech_quant_conv.")}
            torch.save({"state_dict": incomplete}, main_checkpoint)
            with self.assertRaises(ValueError):
                initialize_model(config_path, main_checkpoint, "cpu")

    def test_strict_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "vae.ckpt")
            torch.save({"state_dict": self.model.state_dict()}, path)
            loaded = AutoencoderKL(**self.cfg, ckpt_path=path, require_contrastive_checkpoint=True)
            torch.testing.assert_close(loaded.text_latent_proj.weight, self.model.text_latent_proj.weight)
            torch.save({"state_dict": {}}, path)
            with self.assertRaises(ValueError):
                AutoencoderKL(**self.cfg, ckpt_path=path, require_contrastive_checkpoint=True)


if __name__ == "__main__":
    unittest.main()
