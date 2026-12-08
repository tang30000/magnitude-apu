//! Qwen3 (`qwen3`) and Qwen3-MoE (`qwen3moe`) artifact recognition and numerical interpretation.

mod family;

pub use family::Qwen3Family;
pub use magnitude_family_contracts::FamilyError as Error;

use magnitude_artifacts::{
    PackageIdentity,
    gguf::{Directory, Value},
};
use magnitude_family_common::{Metadata, Tensors, rotary};
use magnitude_family_contracts::{
    ActivationDType, ActivationFunction, Attention, AttentionGate, AttentionSinks, Block, Decoder,
    DenseFfn, EmbeddingScale, EntryForm, ExitForm, ExitNorm, ExpertSelection, FamilyId,
    FeedForwardUp, HeadNorm, HistoryRows, HistorySource, InputNorm, InputSemantics,
    MediaRowAttention, ModelDefinition, Operator, OutputForm, OutputProjection, ProjectedRows,
    QueryKeys, QueryProjection, ResidualForm, RmsNorm, RouteNormalization, RoutedFfn, Router,
    RouterInput, RowProducer, RowRounding, ScoreFunction, Sublayer, TokenDomain, ValueNorm,
    ValueSource, WeightDescriptor, checked_product,
};

pub const FAMILY_IDS: &[&str] = &["qwen3", "qwen3moe"];

fn product(dimensions: &[u64]) -> Result<u64, Error> {
    checked_product(dimensions).map_err(|error| Error::invalid(error.to_string()))
}

struct MoEConfig {
    experts: u64,
    selected: u64,
    intermediate: u64,
}

/// Build the numerical definition of a recognized `qwen3` or `qwen3moe` package.
pub fn inspect_components(
    directory: &Directory,
    projector: Option<&Directory>,
    identity: PackageIdentity,
) -> Result<ModelDefinition, Error> {
    let (arch, routed) = match directory
        .value("general.architecture")
        .and_then(Value::string)
    {
        Some("qwen3") => ("qwen3", false),
        Some("qwen3moe") => ("qwen3moe", true),
        Some(other) => {
            return Err(Error::invalid(format!(
                "GGUF architecture {other:?} is not \"qwen3\" or \"qwen3moe\""
            )));
        }
        None => return Err(Error::invalid("missing GGUF architecture")),
    };
    if projector.is_some() {
        return Err(Error::invalid("qwen3 has no vision projector"));
    }

    let m = Metadata::new(directory, arch);
    m.reject_rope_scaling()?;
    let block_count = m.bounded_block_count("block_count")?;
    let context_limit = m.integer("context_length")?;
    let hidden = m.integer("embedding_length")?;
    let heads = m.integer("attention.head_count")?;
    let kv_heads = m.optional_integer("attention.head_count_kv")?.unwrap_or(heads);
    let width = match m.optional_integer("attention.key_length")? {
        Some(w) => w,
        None => {
            if !hidden.is_multiple_of(heads) {
                return Err(Error::invalid(
                    "embedding width is not a whole number of heads",
                ));
            }
            hidden / heads
        }
    };
    if m.optional_integer("attention.value_length")?.unwrap_or(width) != width {
        return Err(Error::invalid(
            "value head width differs from key head width",
        ));
    }
    let epsilon = m.positive_number("attention.layer_norm_rms_epsilon")?;
    let base = m.positive_number("rope.freq_base")?;
    let rotary_dim = m.optional_integer("rope.dimension_count")?.unwrap_or(width);
    if rotary_dim == 0 || rotary_dim > width || !rotary_dim.is_multiple_of(2) {
        return Err(Error::invalid(
            "rotary dimension must be a positive even number at most the head width",
        ));
    }
    // Qwen3/Qwen3MoE GGUFs already store NEOX half-split pairs matching RotaryLayout::HALF_SPLIT_LEADING.
    let rotary = rotary::table(rotary_dim, width, base)?;

    let (moe, dense_intermediate) = if routed {
        m.ignore("feed_forward_length");
        let moe = MoEConfig {
            experts: m.integer("expert_count")?,
            selected: m.integer("expert_used_count")?,
            intermediate: m.integer("expert_feed_forward_length")?,
        };
        (Some(moe), 0)
    } else {
        (None, m.integer("feed_forward_length")?)
    };

    let query_rows = product(&[heads, width])?;
    let key_rows = product(&[kv_heads, width])?;
    let rms = |weight: WeightDescriptor| RmsNorm { weight, epsilon };

    let mut tensors = Tensors::new(&m)?;
    let vocabulary = m.vocab_size(tensors.rows("token_embd.weight")?)?;
    let embedding = tensors.bind("token_embd.weight", &[vocabulary, hidden])?;
    let output_norm = tensors.bind("output_norm.weight", &[hidden])?;
    let output = tensors.bind(
        if tensors.contains("output.weight") {
            "output.weight"
        } else {
            &embedding.name
        },
        &[vocabulary, hidden],
    )?;

    let blocks = (0..block_count)
        .map(|index| {
            let prefix = format!("blk.{index}.");
            let mut weight = |name: &str, shape: &[u64]| -> Result<WeightDescriptor, Error> {
                Ok(tensors.bind(&format!("{prefix}{name}"), shape)?)
            };
            let attention = Attention {
                heads,
                kv_heads,
                width,
                query: QueryProjection::Full(weight("attn_q.weight", &[query_rows, hidden])?),
                query_keys: QueryKeys::Direct,
                gate: AttentionGate::None,
                query_norm: HeadNorm::Rms(rms(weight("attn_q_norm.weight", &[width])?)),
                history: vec![HistorySource::visible(HistoryRows::Own(
                    RowProducer::Projected(ProjectedRows {
                        key: weight("attn_k.weight", &[key_rows, hidden])?,
                        value: ValueSource::Projected(weight("attn_v.weight", &[key_rows, hidden])?),
                        key_conv: None,
                        value_conv: None,
                        key_norm: HeadNorm::Rms(rms(weight("attn_k_norm.weight", &[width])?)),
                        value_norm: ValueNorm::None,
                        domain: TokenDomain::Token,
                        rounding: RowRounding::None,
                    }),
                ))],
                rotary: rotary.clone(),
                relative_bias: None,
                log_scale: None,
                scale: 1.0 / (width as f64).sqrt(),
                media_rows: MediaRowAttention::Causal,
                sinks: AttentionSinks::None,
                output: OutputProjection::Full(weight("attn_output.weight", &[hidden, query_rows])?),
            };
            let feed_forward = match &moe {
                Some(cfg) => Operator::RoutedFfn(Box::new(RoutedFfn {
                    experts: cfg.experts,
                    selected: cfg.selected,
                    intermediate: cfg.intermediate,
                    router: Router {
                        weight: weight("ffn_gate_inp.weight", &[cfg.experts, hidden])?,
                        input: RouterInput::Operator,
                        score: ScoreFunction::Softmax,
                        selection: ExpertSelection::TopK { bias: None },
                        media_bias: None,
                        normalization: RouteNormalization::Sum,
                        scale: 1.0,
                    },
                    expert_up: FeedForwardUp::Gated {
                        activation: ActivationFunction::Silu,
                        limit: None,
                        gate: weight(
                            "ffn_gate_exps.weight",
                            &[cfg.experts, cfg.intermediate, hidden],
                        )?,
                        up: weight(
                            "ffn_up_exps.weight",
                            &[cfg.experts, cfg.intermediate, hidden],
                        )?,
                    },
                    expert_down: weight(
                        "ffn_down_exps.weight",
                        &[cfg.experts, hidden, cfg.intermediate],
                    )?,
                    expert_scale: None,
                    expert_output_norm: None,
                    input_basis: None,
                    latent: None,
                    shared: None,
                })),
                None => Operator::DenseFfn(Box::new(DenseFfn {
                    intermediate: dense_intermediate,
                    up: FeedForwardUp::Gated {
                        activation: ActivationFunction::Silu,
                        limit: None,
                        gate: weight("ffn_gate.weight", &[dense_intermediate, hidden])?,
                        up: weight("ffn_up.weight", &[dense_intermediate, hidden])?,
                    },
                    down: weight("ffn_down.weight", &[hidden, dense_intermediate])?,
                })),
            };
            Ok(Block {
                sublayers: vec![
                    Sublayer {
                        input: InputNorm::Rms(rms(weight("attn_norm.weight", &[hidden])?)),
                        op: Operator::Attention(Box::new(attention)),
                        post_conv: None,
                        output: OutputForm::Residual,
                    },
                    Sublayer {
                        input: InputNorm::Rms(rms(weight("ffn_norm.weight", &[hidden])?)),
                        op: feed_forward,
                        post_conv: None,
                        output: OutputForm::Residual,
                    },
                ],
                transition: None,
            })
        })
        .collect::<Result<Vec<_>, Error>>()?;

    m.finish()?;
    tensors.finish()?;

    let definition = ModelDefinition {
        family: FamilyId(arch.into()),
        artifact_identity: identity,
        inputs: InputSemantics { coordinate_axes: 1 },
        decoder: Decoder {
            activation_dtype: ActivationDType::BF16,
            hidden,
            vocabulary,
            context_limit,
            residual: ResidualForm::Single,
            entry: EntryForm {
                embedding,
                scale: EmbeddingScale::Unit,
                norm: None,
                per_layer: None,
            },
            blocks,
            exit: ExitForm {
                norm: ExitNorm::Rms(rms(output_norm)),
                output,
                softcap: None,
                unpadded_vocabulary: None,
            },
        },
        head: None,
        vision: None,
        draft: None,
    };
    definition
        .validate()
        .map_err(|error| Error::invalid(error.to_string()))?;
    Ok(definition)
}
