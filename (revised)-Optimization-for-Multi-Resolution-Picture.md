# Two sub-problems encountered by multi-size input(Multi-Resolution Picture)
When the stable diffusion task is actually deployed, it needs to support multi-shape inference. Currently, one graph for each shape is used to implement it. An actual user needs 9 types of input, corresponding to 9 graphs. There are two problems with using multiple graphs.

Problem 1, constant folding of the newly generated tensor, there is no sharing between multiple graphs, resulting in redundant overhead. For each graph whose input is different but otherwise the same, the compilation will perform constant folding, and the constant folding will calculate the constants that have nothing to do with the input at compile time, so that there is no need to calculate at runtime. The problem is that a new tensor will be generated, and if each graph generates its own new tensor, there will be redundancy between multiple graphs.

Problem 2, there are multiple graphs, and the compilation is started when the online service is launched, which takes a long time. The user reported that the cpu of the online machine is relatively weak, and the compilation is slow. They hope that the offline compilation can be done well, and it can be directly loaded and used online. Because the compilation is triggered by the predictive interface, stable diffusion unet compiles 9 graphs (6.5s each, 58.5s in total) and executes 9 input inferences, with a total time of about 150s (tested on oneflow 15 machine).

# Currently added solutions
For problem 1, multiple graphs share the pass-optimized graph and constant folded parameters. For the 9 kinds of inputs of stable diffusion, enabling sharing can save nearly half of the video memory overhead, and save 28% of the compilation time for each graph.

For problem 2, offline compilation is supported, and the runtime state such as the execution plan after graph compilation is saved. After compiling once, all online services can load the compilation results and use them. Using graph loading, stable diffusion unet loads 9 graphs, each less than 1s, a total of about 8s, while it took 150s before.

The above methods applicable to scenarios where the input shape of online inference is limited can significantly reduce GPU memory and compilation time. Suitable for optimizing online services that are limited to a few input sizes.

# Instructions for usage
Follow the readme to install the latest version diffusers of oneflow: https://github.com/Oneflow-Inc/diffusers

Then you can run the test:

python3 diffusers/examples/text_to_image_graph_load.py
## Compile and share between graphs with different input shapes but the same parameters
Just turn on pipe.enable_graph_share_mem();

After opening, multiple graphs with different input shapes but the same parameters can be shared:

Compiled pass optimization results;
Constant folded parameters;
This can save memory and compile time;

In addition, sorting the input shape from large to small to trigger graph compilation can make the memory-sharing effect of the activation part better and further reduce the memory.

## Load the compiled result of graph
### Compile and save graph
Turn on pipe.enable_save_graph();
Call pipe to generate images, which will trigger compilation and cache the compilation results;
Call pipe.save_graph(graph_save_path) to save the graph, and the cached compilation results will be saved at this time; note that the graph_save_path folder needs to already exist;
The graph cached under the graph cache of the previous pipe is stored under graph_save_path;

### Load the graph and use
Execute pipe.load_graph(graph_save_path, compile_unet=True, compile_vae=True), the previously saved cache will be restored
In this way, the previously saved graph is loaded into the graph cache of the pipe, and when the pipe is called for inference later, it will hit the cache of the graph, thus avoiding compilation;

## Here is a test case
You can run through to verify this feature: https://github.com/Oneflow-Inc/diffusers/blob/main/examples/text_to_image_graph_load.py

# Related issues
https://github.com/Oneflow-Inc/diffusers/pull/83#issuecomment-1413122072
https://github.com/Oneflow-Inc/diffusers/issues/75
https://github.com/Oneflow-Inc/diffusers/issues/98