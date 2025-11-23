from models import ResNet, classifier, gan_networks

encoders_map = {
    "resnet18": ResNet.resnet18,
    "resnet50": ResNet.resnet50,
    "convnet": ResNet.ConvNet,
}

classifiers_map = {
    "base": classifier.Classifier,
}

generators_map = {
    "base": gan_networks.Generator,
}

discriminators_map = {
    "base": gan_networks.Discriminator,
}


def get_encoder(name):
    if name not in encoders_map:
        raise ValueError("Name of network unknown %s" % name)

    def get_network_fn(**kwargs):
        return encoders_map[name](**kwargs)

    return get_network_fn


def get_encoder_from_config(config):
    return get_encoder(config["name"])()


def get_classifier(name):
    if name not in classifiers_map:
        raise ValueError("Name of network unknown %s" % name)

    def get_network_fn(**kwargs):
        return classifiers_map[name](**kwargs)

    return get_network_fn


def get_classifier_from_config(config):
    return get_classifier(config["name"])(
        in_dim=config["in_dim"], num_classes=config["num_classes"]
    )


def get_generator(name):
    if name not in generators_map:
        raise ValueError("Name of generator unknown %s" % name)

    def get_network_fn(**kwargs):
        return generators_map[name](**kwargs)

    return get_network_fn


def get_generator_from_config(config):
    return get_generator(config["name"])(
        noise_dim=config.get("noise_dim", 100),
        feature_dim=config["feature_dim"],
        hidden_dims=config.get("hidden_dims", None),
    )


def get_discriminator(name):
    if name not in discriminators_map:
        raise ValueError("Name of discriminator unknown %s" % name)

    def get_network_fn(**kwargs):
        return discriminators_map[name](**kwargs)

    return get_network_fn


def get_discriminator_from_config(config):
    return get_discriminator(config["name"])(
        feature_dim=config["feature_dim"],
        hidden_dims=config.get("hidden_dims", None),
        gan_type=config.get("gan_type", "vanilla"),
    )
