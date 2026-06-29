# Readfish ViroCatch Plugin

The plugin entry point is:

```text
readfish_plugin/virocatch.py
```

It wraps the modified mappy aligner as:

```python
Aligner = partial(_Aligner, Aligners.VIROCATCH)
```

## Decision Flow

For adaptive-region reads:

1. If no sequence is available, return `Decision.no_seq`.
2. Run ViroCatch minimap2 first.
3. If the best minimap2 alignment passes `mapq_threshold`, classify as `Decision.virus`.
4. If minimap2 does not pass and sequence length is below `min_cnn_bases`, return `Decision.below_min_chunks`.
5. Otherwise run ViroCatch CNN fallback.
6. If CNN score passes the selected prefix threshold, classify as `Decision.virus`.
7. Otherwise classify as `Decision.non_virus`.

Control-region reads are bypassed and set to `stop_receiving`.

## CNN Prefix Thresholds

The CNN receives up to `max_cnn_bases` bases. The raw CNN score is thresholded using the threshold for the selected prefix length:

```toml
cnn_threshold_200bp = 0.48
cnn_threshold_400bp = 0.03
cnn_threshold_600bp = 0.01
cnn_threshold_800bp = 0.01
cnn_threshold_1000bp = 0.01
```

The TSV logs retain diagnostic fields such as:

```text
decision_stage
minimap2_mapq
minimap2_mapq_threshold
minimap2_decision
cnn_input_length
cnn_threshold_prefix_length
cnn_threshold
cnn_score
cnn_decision
```

## Performance Settings

For playback on the tested GPU environment:

```toml
cnn_batch_size = 32
inference_precision = "fp16"
```

`fp16` uses `torch.autocast(device_type="cuda", dtype=torch.float16)` during ViroCatch CNN inference.
