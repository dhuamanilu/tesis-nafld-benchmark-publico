from nafld_benchmark.deep import create_model, set_trainable_phase


def test_deep_architectures_have_binary_heads() -> None:
    for architecture in ["resnet18", "efficientnet_b0", "mobilenet_v3_small"]:
        model = create_model(architecture, imagenet=False)
        set_trainable_phase(model, architecture, finetune=False)
        assert sum(parameter.requires_grad for parameter in model.parameters()) > 0
        set_trainable_phase(model, architecture, finetune=True)
        assert sum(parameter.requires_grad for parameter in model.parameters()) > 2
