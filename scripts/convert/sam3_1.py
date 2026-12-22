import torch


def load_detector(path):
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if "detector.backbone.vision_backbone.propagation_convs.0.conv_1x1.weight" not in state:
        raise ValueError("Expected facebook/sam3.1 sam3.1_multiplex.pt")
    out = {}

    def get(name):
        return state["detector." + name]

    def layer(src, dst):
        for suffix in (".weight", ".bias"):
            out[dst + suffix] = get(src + suffix)

    def attention(src, dst, *, vision=False, text=False):
        for suffix in ("weight", "bias"):
            packed = get(src + (".qkv." if vision else ".in_proj_") + suffix)
            for qkv, tensor in zip("qkv", packed.chunk(3), strict=True):
                out[f"{dst}.{qkv}_proj.{suffix}"] = tensor
        layer(src + (".proj" if vision else ".out_proj"), dst + (".out_proj" if text else ".o_proj"))

    vision = "backbone.vision_backbone."
    trunk = vision + "trunk."
    out["vision_encoder.backbone.embeddings.position_embeddings"] = get(trunk + "pos_embed")[:, 1:]
    out["vision_encoder.backbone.embeddings.patch_embeddings.projection.weight"] = get(trunk + "patch_embed.proj.weight")
    layer(trunk + "ln_pre", "vision_encoder.backbone.layer_norm")
    for i in range(32):
        src = f"{trunk}blocks.{i}."
        dst = f"vision_encoder.backbone.layers.{i}."
        attention(src + "attn", dst + "attention", vision=True)
        for j in (1, 2):
            layer(src + f"norm{j}", dst + f"layer_norm{j}")
            layer(src + f"mlp.fc{j}", dst + f"mlp.fc{j}")

    for i in range(3):
        src = f"{vision}convs.{i}."
        dst = f"vision_encoder.neck.fpn_layers.{i}."
        layer(src + "conv_1x1", dst + "proj1")
        layer(src + "conv_3x3", dst + "proj2")
        if i == 0:
            layer(src + "dconv_2x2_0", dst + "scale_layers.0")
            layer(src + "dconv_2x2_1", dst + "scale_layers.2")
        elif i == 1:
            layer(src + "dconv_2x2", dst + "scale_layers.0")

    language = "backbone.language_backbone.encoder."
    text = "text_encoder.text_model."
    out[text + "embeddings.position_embedding.weight"] = get(language + "positional_embedding")
    out[text + "embeddings.token_embedding.weight"] = get(language + "token_embedding.weight")
    out["text_encoder.text_projection.weight"] = get(language + "text_projection").T
    layer(language + "ln_final", text + "final_layer_norm")
    layer("backbone.language_backbone.resizer", "text_projection")
    for i in range(24):
        src = f"{language}transformer.resblocks.{i}."
        dst = f"{text}encoder.layers.{i}."
        attention(src + "attn", dst + "self_attn", text=True)
        layer(src + "ln_1", dst + "layer_norm1")
        layer(src + "ln_2", dst + "layer_norm2")
        layer(src + "mlp.c_fc", dst + "mlp.fc1")
        layer(src + "mlp.c_proj", dst + "mlp.fc2")

    geo = "geometry_encoder."
    for name in ("label_embed.weight", "cls_embed.weight"):
        out[geo + name] = get(geo + name)
    for name in ("boxes_direct_project", "boxes_pool_project", "boxes_pos_enc_project", "final_proj"):
        layer(geo + name, geo + name)
    layer(geo + "norm", geo + "prompt_layer_norm")
    layer(geo + "img_pre_norm", geo + "vision_layer_norm")
    layer(geo + "encode_norm", geo + "output_layer_norm")

    for source, target, count in (
        ("geometry_encoder.encode", "geometry_encoder.layers", 3),
        ("transformer.encoder.layers", "detr_encoder.layers", 6),
        ("transformer.decoder.layers", "detr_decoder.layers", 6),
    ):
        for i in range(count):
            src = f"{source}.{i}."
            dst = f"{target}.{i}."
            attention(src + "self_attn", dst + "self_attn")
            layer(src + "linear1", dst + "mlp.fc1")
            layer(src + "linear2", dst + "mlp.fc2")
            if target == "detr_decoder.layers":
                attention(src + "cross_attn", dst + "vision_cross_attn")
                attention(src + "ca_text", dst + "text_cross_attn")
                layer(src + "catext_norm", dst + "text_cross_attn_layer_norm")
                layer(src + "norm1", dst + "vision_cross_attn_layer_norm")
                layer(src + "norm2", dst + "self_attn_layer_norm")
                layer(src + "norm3", dst + "mlp_layer_norm")
            else:
                attention(src + "cross_attn_image", dst + "cross_attn")
                for j in (1, 2, 3):
                    layer(src + f"norm{j}", dst + f"layer_norm{j}")

    decoder = "transformer.decoder."
    for name in ("presence_token.weight", "query_embed.weight", "reference_points.weight"):
        out["detr_decoder." + name] = get(decoder + name)
    layer(decoder + "norm", "detr_decoder.output_layer_norm")
    layer(decoder + "presence_token_out_norm", "detr_decoder.presence_layer_norm")
    for src, dst, count in (
        (decoder + "bbox_embed", "detr_decoder.box_head", 3),
        (decoder + "presence_token_head", "detr_decoder.presence_head", 3),
        (decoder + "ref_point_head", "detr_decoder.ref_point_head", 2),
        (decoder + "boxRPB_embed_x", "detr_decoder.box_rpb_embed_x", 2),
        (decoder + "boxRPB_embed_y", "detr_decoder.box_rpb_embed_y", 2),
        ("dot_prod_scoring.prompt_mlp", "dot_product_scoring.text_mlp", 2),
    ):
        for i in range(count):
            layer(f"{src}.layers.{i}", f"{dst}.layer{i + 1}")
    layer("dot_prod_scoring.prompt_mlp.out_norm", "dot_product_scoring.text_mlp_out_norm")
    layer("dot_prod_scoring.prompt_proj", "dot_product_scoring.text_proj")
    layer("dot_prod_scoring.hs_proj", "dot_product_scoring.query_proj")

    head = "segmentation_head."
    attention(head + "cross_attend_prompt", "mask_decoder.prompt_cross_attn")
    layer(head + "cross_attn_norm", "mask_decoder.prompt_cross_attn_norm")
    layer(head + "instance_seg_head", "mask_decoder.instance_projection")
    layer(head + "semantic_seg_head", "mask_decoder.semantic_projection")
    for i in range(3):
        layer(f"{head}mask_predictor.mask_embed.layers.{i}", f"mask_decoder.mask_embedder.layers.{i}")
        for name in ("conv_layers", "norms"):
            key = f"pixel_decoder.{name}.{i}"
            layer(head + key, "mask_decoder." + key)
    return out
