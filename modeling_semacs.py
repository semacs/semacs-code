import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel, Wav2Vec2BertModel

from configuration_semacs import SemacsConfig
from vq.codec_encoder import CodecEncoder, CodecEncoder_Transformer
from vq.codec_decoder_vocos import CodecDecoderVocos, VocosBackbone, ISTFTHead
from vq.module import SemanticEncoder, SemanticDecoder, SpeakerEncoder, SpeakerDecoder, UpConv
from vq.whisper_encoder.modeling_whisper import WhisperVQEncoder
from transformers import WhisperFeatureExtractor
import librosa



class SemacsPretrainedModel(PreTrainedModel):
    config_class = SemacsConfig

    def __init__(self, config: SemacsConfig):
        super().__init__(config)
        self.config = config
        self.speaker_model = None

        # ----------------------------
        # Semantic Encoder / Decoder
        # ----------------------------
        self.semantic_model = WhisperVQEncoder.from_pretrained("zai-org/glm-4-voice-tokenizer")
        
        
        self.semantic_model.eval()

        self.semantic_model._freeze_parameters()
        self.semantic_model.requires_grad_(False)

        hidden_size = config.semantic_hidden_size
        self.SemanticEncoder_module = SemanticEncoder(hidden_size, hidden_size, hidden_size)
        self.SemanticDecoder_module = SemanticDecoder(hidden_size, hidden_size, hidden_size)

        # ----------------------------
        # Codec Encoder
        # ----------------------------
        enccfg = config.model["codec_encoder"]


        self.CodecEnc = CodecEncoder_Transformer(
            ngf=enccfg["ngf"],
            up_ratios=enccfg["up_ratios"],
            dilations=enccfg["dilations"],
            hidden_dim=enccfg["hidden_dim"],
            output_dim=enccfg["output_dim"],
            depth=enccfg["depth"],
            heads=enccfg["heads"],
            pos_meb_dim=enccfg["pos_meb_dim"],
        )

        # ----------------------------
        # Codec Decoder
        # ----------------------------
        deccfg = config.model["codec_decoder"]
        self.generator = CodecDecoderVocos(
            hidden_dim=deccfg["hidden_dim"],
            depth=deccfg["depth"],
            heads=deccfg["heads"],
            pos_meb_dim=deccfg["pos_meb_dim"],
            hop_length=320,
            vq_num_quantizers=deccfg["vq_num_quantizers"],
            vq_dim=deccfg["vq_dim"],
            vq_commit_weight=deccfg["vq_commit_weight"],
            vq_weight_init=deccfg["vq_weight_init"],
            vq_full_commit_loss=deccfg["vq_full_commit_loss"],
            codebook_size=deccfg["codebook_size"],
            codebook_dim=deccfg["codebook_dim"],
        )

        # ----------------------------
        # Fusion Layers
        # ----------------------------
        concat_dim = hidden_size + enccfg["output_dim"]
        self.fc_prior = nn.Linear(concat_dim, 2048)
        self.fc_post_a = nn.Linear(2048, deccfg["hidden_dim"])
        self.fc_post_s = nn.Linear(2048, enccfg["output_dim"])
        self.fc_post_sp = nn.Linear(2048, 1024)

        self.conv_downsampler = nn.Sequential(
                nn.LeakyReLU(0.2),
                nn.Conv1d(
                    enccfg["output_dim"],
                    enccfg["output_dim"],
                    kernel_size=8,
                    stride=4,
                    padding=2,
                    # groups=groups,
                ),
        )


        self.vq_upsample = nn.Sequential(
                nn.LeakyReLU(0.2),
                nn.ConvTranspose1d(
                    in_channels=2048,
                    out_channels=2048,
                    kernel_size=8,
                    stride=4,
                    padding=2,
                    output_padding=0,
                ),
        )
        

        self.SpeakerDecoder_module = SpeakerDecoder(
            code_dim=1024,
            output_dim=256,
            hidden_dim=1024
        )

    def forward(self, wav, feat):
        vq_emb = self.CodecEnc(wav.unsqueeze(1)).transpose(1, 2)

        vq_emb = self.conv_downsampler(vq_emb)
        with torch.no_grad():
            semantic_output = self.semantic_model(**feat)

            semantic_target = semantic_output.last_hidden_state.detach()

        
        semantic_target = semantic_target.transpose(1, 2)
        semantic_processed = self.SemanticEncoder_module(semantic_target)

        if self.speaker_model:
            with torch.no_grad():
                speaker_emb = self.speaker_model(wav.squeeze(1))
                speaker_emb = speaker_emb.detach()


        # vq_emb, semantic_processed = self._align_lengths(vq_emb, semantic_processed)
        if vq_emb.shape[-1] != semantic_processed.shape[-1]:
            min_len = min(vq_emb.shape[-1], semantic_processed.shape[-1])
            vq_emb = vq_emb[:, :, :min_len]
            semantic_processed = semantic_processed[:, :, :min_len]


        vq_emb = torch.cat([semantic_processed, vq_emb], dim=1)
        vq_emb = self.fc_prior(vq_emb.transpose(1, 2)).transpose(1, 2)

        vq_post_emb, vq_code, vq_loss = self.generator(vq_emb, vq=True)

        speaker_recon_loss = 0.0


        if self.speaker_model:
            speaker_recon = self.fc_post_sp(vq_post_emb.transpose(1, 2)).transpose(1, 2)
            
            speaker_recon = self.SpeakerDecoder_module(speaker_recon)
            speaker_recon_loss = 1 - F.cosine_similarity(speaker_recon, speaker_emb, dim=-1).mean()

        vq_post_emb = self.vq_upsample(vq_post_emb)

        semantic_recon = self.fc_post_s(vq_post_emb.transpose(1, 2)).transpose(1, 2)
        semantic_recon = self.SemanticDecoder_module(semantic_recon)

       


        
        y_, _ = self.generator(self.fc_post_a(vq_post_emb.transpose(1, 2)), vq=False)
        y = wav.unsqueeze(1)


        if semantic_recon.shape[-1] != semantic_target.shape[-1]:

            min_len = min(semantic_recon.shape[-1], semantic_target.shape[-1])
            semantic_recon = semantic_recon[:, :, :min_len]
            semantic_target = semantic_target[:, :, :min_len]

        return {
            "gt_wav": y,
            "gen_wav": y_,
            "vq_loss": vq_loss,
            "vq_code": vq_code,
            "semantic_recon_loss": F.mse_loss(semantic_recon, semantic_target),
            "speaker_recon_loss": speaker_recon_loss,
        }



class SEMACS(PreTrainedModel):
    config_class = SemacsConfig

    def __init__(self, config: SemacsConfig):
        super().__init__(config)
        self.config = config

        # ----------------------------
        # Semantic Encoder / Decoder
        # ----------------------------
        self.semantic_model = WhisperVQEncoder.from_pretrained("zai-org/glm-4-voice-tokenizer")
        self.semantic_processor = WhisperFeatureExtractor.from_pretrained("zai-org/glm-4-voice-tokenizer")
        
        self.semantic_model.eval()

        self.semantic_model._freeze_parameters()
        self.semantic_model.requires_grad_(False)

        hidden_size = config.semantic_hidden_size
        self.SemanticEncoder_module = SemanticEncoder(hidden_size, hidden_size, hidden_size)
        self.SemanticDecoder_module = SemanticDecoder(hidden_size, hidden_size, hidden_size)

        # ----------------------------
        # Codec Encoder
        # ----------------------------
        enccfg = config.model["codec_encoder"]

        # self.CodecEnc = CodecEncoder_Transformer()
        self.CodecEnc = CodecEncoder_Transformer(
            ngf=enccfg["ngf"],
            up_ratios=enccfg["up_ratios"],
            dilations=enccfg["dilations"],
            hidden_dim=enccfg["hidden_dim"],
            output_dim=enccfg["output_dim"],
            depth=enccfg["depth"],
            heads=enccfg["heads"],
            pos_meb_dim=enccfg["pos_meb_dim"],
        )

        # ----------------------------
        # Codec Decoder
        # ----------------------------
        deccfg = config.model["codec_decoder"]

        self.generator = CodecDecoderVocos(
            hidden_dim=deccfg["hidden_dim"],
            depth=deccfg["depth"],
            heads=deccfg["heads"],
            pos_meb_dim=deccfg["pos_meb_dim"],
            hop_length=deccfg["hop_length"],
            vq_num_quantizers=deccfg["vq_num_quantizers"],
            vq_dim=deccfg["vq_dim"],
            vq_commit_weight=deccfg["vq_commit_weight"],
            vq_weight_init=deccfg["vq_weight_init"],
            vq_full_commit_loss=deccfg["vq_full_commit_loss"],
            codebook_size=deccfg["codebook_size"],
            codebook_dim=deccfg["codebook_dim"],
        )

        # ----------------------------
        # Fusion Layers
        # ----------------------------
        concat_dim = hidden_size + enccfg["output_dim"]
        self.fc_prior = nn.Linear(concat_dim, 2048)
        self.fc_post_a = nn.Linear(2048, deccfg["hidden_dim"])


        self.conv_downsampler = nn.Sequential(
                nn.LeakyReLU(0.2),
                nn.Conv1d(
                    enccfg["output_dim"],
                    enccfg["output_dim"],
                    kernel_size=8,
                    stride=4,
                    padding=2,
                    # groups=groups,
                ),
        )


        self.vq_upsample = nn.Sequential(
                nn.LeakyReLU(0.2),
                nn.ConvTranspose1d(
                    in_channels=2048,
                    out_channels=2048,
                    kernel_size=8,
                    stride=4,
                    padding=2,
                    output_padding=0,
                ),
        )
    


    def encode(self, file_path):
        wav, sr = librosa.load(file_path, sr=16000, mono=True)
        wav_tensor = torch.from_numpy(wav).float().unsqueeze(0)


        # Initialize model and extractor
        

        pooling_kernel_size = self.semantic_model.config.pooling_kernel_size or 1

        stride = self.semantic_model.conv1.stride[0] * self.semantic_model.conv2.stride[0] * pooling_kernel_size * self.semantic_processor.hop_length

        wav_pad = torch.nn.functional.pad(torch.from_numpy(wav), (640, 640)).numpy()
        feat = self.semantic_processor(
            raw_speech=wav_pad,
            sampling_rate=16000,
            return_tensors="pt",
            # padding=True,
            return_attention_mask=True,
            padding="longest", pad_to_multiple_of=stride
        )
        feat = {
            key: value.to(self.device) if isinstance(value, torch.Tensor) else value
            for key, value in feat.items()
        }

        with torch.no_grad():
            vq_emb = self.CodecEnc(wav_tensor.unsqueeze(1).to(self.device)).transpose(1, 2)
            vq_emb = self.conv_downsampler(vq_emb)

        
            semantic_output = self.semantic_model(**feat)

            semantic_target = semantic_output.last_hidden_state.detach()

        
            semantic_target = semantic_target.transpose(1, 2)
            
            semantic_processed = self.SemanticEncoder_module(semantic_target)

            if vq_emb.shape[-1] != semantic_processed.shape[-1]:

                min_len = min(vq_emb.shape[-1], semantic_processed.shape[-1])
                vq_emb = vq_emb[:, :, :min_len]
                semantic_processed = semantic_processed[:, :, :min_len]

            vq_emb = torch.cat([semantic_processed, vq_emb], dim=1)
            vq_emb = self.fc_prior(vq_emb.transpose(1, 2)).transpose(1, 2)

            _, vq_code, _ = self.generator(vq_emb, vq=True)
        
        return vq_code
    def decode(self, vq_code):

        with torch.no_grad():

            vq_post_emb = self.generator.quantizer.get_output_from_indices(vq_code.transpose(1, 2))
            
            vq_post_emb = self.vq_upsample(vq_post_emb.transpose(1, 2))

            recon_audio, _ = self.generator(self.fc_post_a(vq_post_emb.transpose(1, 2)), vq=False)

            return recon_audio





