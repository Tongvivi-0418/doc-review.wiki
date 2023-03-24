This topic introduces two problems encountered by multi-shape input (Multi-Resolution Picture) and corresponding solutions, and provides detailed usage instructions.

## Two problems and corresponding solutions
When a stable diffusion task is actually deployed, it needs to support multi-shape inference. Currently, one graph for each shape is used to implement it. An actual user needs 9 types of inputs, corresponding to 9 graphs. There are two problems with using multiple graphs:

### Optimization 1: Improve CUDA memory
**Problem**: Constant folding of the newly generated tensor and no sharing between multiple graphs result in redundant overhead. 

**Solution**: Multiple graphs with different input shapes but the same parameters share the pass-optimized graph and constant folded parameters. 

**Usage instruction**: 

1. Follow the readme to install the latest version diffusers of Oneflow: https://github.com/Oneflow-Inc/diffusers

2. Then you can run the test:
```
python3 diffusers/examples/text_to_image_graph_load.py
```
3. Turn on `pipe.enable_graph_share_mem()`, and multiple graphs with different input shapes but the same parameters can share:
    - Compiled pass optimization results;
    - Constant folded parameters.

> **Note**: Sorting the input shape from large to small to trigger graph compilation can make the memory-sharing effect of the activation part better and further reduce the memory.

### Optimization 2: Reduce online compilation time
**Problem**: Multiple-graph compilation that started when the online service is launched takes a long time.

**Solution**: Support offline compilation and save the runtime state such as the execution plan after graph compilation. After compiling once, all online services can load the compilation results and use them. 

**Usage instruction**: 
1. Follow the readme to install the latest version diffusers of Oneflow: https://github.com/Oneflow-Inc/diffusers

2. Then you can run the test:
```
python3 diffusers/examples/text_to_image_graph_load.py
```
To compile and save graph:
1. Turn on `pipe.enable_save_graph()`;
2. Call pipe to generate images, which will trigger compilation and cache the compilation results;
3. Call `pipe.save_graph(graph_save_path)` to save the graph.
The cached compilation results will be saved at this time.

> **Note**: The graph_save_path folder needs to already exist, and the graph cached under the graph cache of the previous pipe is stored under graph_save_path.

To load the graph and use:

* Execute `pipe.load_graph(graph_save_path, compile_unet=True, compile_vae=True)`.

The previously saved cache will be restored. In this way, the previously saved graph is loaded into the graph cache of the pipe, and when the pipe is called for inference later, it will hit the cache of the graph, thus avoiding compilation.

> **Note**: You can run through to verify this feature: https://github.com/Oneflow-Inc/diffusers/blob/main/examples/text_to_image_graph_load.py.

## Optimization Significance
For problem 1 mentioned above, the compilation of each graph whose input is different but otherwise the same will perform constant folding, which will calculate the constants that have nothing to do with the input at compile time. Therefore, it is unnecessary to calculate them repeatedly at runtime. The problem is that a new tensor will be generated, and each graph generating its own new tensor will lead to redundancy between multiple graphs. For the 9 kinds of inputs of stable diffusion, enabling sharing can save nearly half of the CUDA memory overhead, and save 28% of the compilation time for each graph.

For problem 2 mentioned above, users reported that the online machine CPU is relatively weak, and the compilation is slow. They hope that the offline compilation can be done well, and the compiled graphs can be directly loaded and used online. Because the compilation is triggered by the predictive interface, stable diffusion UNet compiles 9 graphs (6.5s each, 58.5s in total) and executes 9 input inferences, with a total time of about 150s (tested on Oneflow 15 machine). Through optimization, when using graph loading, stable diffusion UNet can load 9 graphs, each less than 1s, a total of about 8s, while it took 150s before.

The above methods **applicable to scenarios where the input shape of online inference is limited** can significantly reduce GPU memory and compilation time. Suitable for optimizing online services that are limited to a few input sizes.

## Related issues
- https://github.com/Oneflow-Inc/diffusers/pull/83#issuecomment-1413122072
- https://github.com/Oneflow-Inc/diffusers/issues/75
- https://github.com/Oneflow-Inc/diffusers/issues/98