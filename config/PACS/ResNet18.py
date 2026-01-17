config = {}

batch_size = 16
epoch = 50
warmup_epoch = 5
warmup_type = "sigmoid"
lr = 0.001
lr_decay_rate = 0.1
lam_const = 5.0  # loss weight for factorization loss
T = 5.0  # temperature param for Gumbel-Softmax: 5 for PACS
k = 308  # 60% of 512 dim
T = 5.0  # temperature param for Gumbel-Softmax: 5 for PACS
k = 308  # 60% of 512 dim

num_classes = 7

config["batch_size"] = batch_size
config["epoch"] = epoch
config["num_classes"] = num_classes
config["lam_const"] = lam_const
config["warmup_epoch"] = warmup_epoch
config["warmup_type"] = warmup_type
config["T"] = T
config["k"] = k

# data configs
data_opt = {
    "image_size": 224,
    "use_crop": True,
    "jitter": 0.4,
    "from_domain": "all",
    "alpha": 1.0,
}

config["data_opt"] = data_opt


# network configs
networks = {}

encoder = {
    "name": "resnet18",
}
networks["encoder"] = encoder

classifier = {"name": "base", "in_dim": 512, "num_classes": num_classes}
networks["classifier"] = classifier

config["networks"] = networks

# =============================================================================
# GAN Configuration (Centralized Control)
# =============================================================================
# Change this single variable to switch between GAN variants.
# The optimizer and architecture will be automatically configured.
GAN_TYPE = "wgan"  # Options: 'vanilla', 'wgan', 'wgan_gp'

# GAN networks
generator = {
    "name": "base",
    "noise_dim": 100,
    "feature_dim": 512,  # Should match encoder output dimension
    "hidden_dims": [256, 512],
}
networks["generator"] = generator

discriminator = {
    "name": "base",
    "feature_dim": 512,
    "hidden_dims": [512, 256],
    "gan_type": "wgan",  # Options: 'vanilla', 'wgan', 'wgan_gp'
    "gan_type": GAN_TYPE,
}
networks["discriminator"] = discriminator

config["networks"] = networks

# GAN training configuration
gan_config = {
    "enabled": True,
    "type": GAN_TYPE,
    "beta_normal": 1.0,  # Weight for Normal loss in lid loss
    "lambda_gp": 10.0,  # Gradient penalty coefficient for WGAN-GP
    "mu0": 0.0,  # Target mean for Normal loss
    "critic_steps": (
        5 if GAN_TYPE != "vanilla" else 1
    ),  # WGAN needs multiple critic steps
    "encoder_lid_weight": 0.1,  # Weight for encoder normal loss in total loss
}
config["gan"] = gan_config


# optimizer configs
optimizer = {}

encoder_optimizer = {
    "optim_type": "sgd",
    "lr": lr,
    "momentum": 0.9,
    "weight_decay": 5e-4,
    "nesterov": True,
    "sched_type": "step",
    "lr_decay_step": int(epoch * 0.8),
    "lr_decay_rate": lr_decay_rate,
}
optimizer["encoder_optimizer"] = encoder_optimizer

classifier_optimizer = {
    "optim_type": "sgd",
    "lr": 10 * lr,
    "momentum": 0.9,
    "weight_decay": 5e-4,
    "nesterov": True,
    "sched_type": "step",
    "lr_decay_step": int(epoch * 0.8),  # Trigger at 80% of total epochs
    "lr_decay_rate": lr_decay_rate,
}
optimizer["classifier_optimizer"] = classifier_optimizer

# GAN optimizers (RMSProp for standard WGAN as per original paper)
generator_optimizer = {
    "optim_type": "rmsprop",
    "lr": 0.00005,  # WGAN paper uses 5e-5
    "alpha": 0.99,
    "weight_decay": 0.0,
    "sched_type": "constant",
}
optimizer["generator_optimizer"] = generator_optimizer

discriminator_optimizer = {
    "optim_type": "rmsprop",
    "lr": 0.00005,  # WGAN paper uses 5e-5
    "alpha": 0.99,
    "weight_decay": 0.0,
    "sched_type": "constant",
}
# =============================================================================
# GAN Optimizer Auto-Selection (Based on GAN_TYPE)
# =============================================================================
if GAN_TYPE == "wgan_gp":
    # WGAN-GP: Adam with beta1=0 (as per Gulrajani et al., 2017)
    generator_optimizer = {
        "optim_type": "adam",
        "lr": 1e-4,
        "betas": (0.0, 0.9),  # Critical: beta1=0 for stable GP training
        "weight_decay": 0.0,
        "sched_type": "constant",
    }
    discriminator_optimizer = {
        "optim_type": "adam",
        "lr": 1e-4,
        "betas": (0.0, 0.9),
        "weight_decay": 0.0,
        "sched_type": "constant",
    }
elif GAN_TYPE == "wgan":
    # WGAN (Weight Clipping): RMSprop (as per Arjovsky et al., 2017)
    generator_optimizer = {
        "optim_type": "rmsprop",
        "lr": 5e-5,
        "alpha": 0.99,
        "weight_decay": 0.0,
        "sched_type": "constant",
    }
    discriminator_optimizer = {
        "optim_type": "rmsprop",
        "lr": 5e-5,
        "alpha": 0.99,
        "weight_decay": 0.0,
        "sched_type": "constant",
    }
else:  # vanilla
    # Vanilla GAN: Adam with beta1=0.5 (standard practice)
    generator_optimizer = {
        "optim_type": "adam",
        "lr": 2e-4,
        "betas": (0.5, 0.999),
        "weight_decay": 0.0,
        "sched_type": "constant",
    }
    discriminator_optimizer = {
        "optim_type": "adam",
        "lr": 2e-4,
        "betas": (0.5, 0.999),
        "weight_decay": 0.0,
        "sched_type": "constant",
    }

optimizer["generator_optimizer"] = generator_optimizer
optimizer["discriminator_optimizer"] = discriminator_optimizer

config["optimizer"] = optimizer
