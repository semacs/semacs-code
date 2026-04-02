from transformers import PretrainedConfig

class SemacsConfig(PretrainedConfig):
    model_type = "semacs"

    def __init__(
        self,
        semantic_hidden_size=1024,
        use_vocos=True,
        model=None,   # nested dict for codec_encoder / codec_decoder
        **kwargs,
    ):
        super().__init__(**kwargs)

        # Core semantic config
        self.semantic_hidden_size = semantic_hidden_size
        self.use_vocos = use_vocos

        # If model subconfig exists, store its subcomponents
        # otherwise set defaults
        default_model_cfg = {
            "codec_encoder": {
                "ngf": 64,
                "up_ratios": [8, 8, 2, 2],
                "dilations": [1, 2, 4, 8],
                "hidden_dim": 1024,
                "depth": 6,
                "heads": 8,
                "pos_meb_dim": 512,
            },

            "codec_decoder": {
                "hidden_dim": 1024,
                "depth": 6,
                "heads": 8,
                "pos_meb_dim": 512,
                "vq_num_quantizers": 8,
                "vq_dim": 256,
                "vq_commit_weight": 0.25,
                "vq_weight_init": "uniform",
                "vq_full_commit_loss": False,
                "codebook_size": 2048,
                "codebook_dim": 256,
            },
        }

        if model is None:
            model = default_model_cfg
        else:
            # Fill missing keys with defaults
            for subkey, subdict in default_model_cfg.items():
                if subkey not in model:
                    model[subkey] = subdict
                else:
                    for k, v in subdict.items():
                        model[subkey].setdefault(k, v)

        self.model = model
