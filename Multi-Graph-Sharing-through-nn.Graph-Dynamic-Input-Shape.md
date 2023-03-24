To reduce the redundant overhead caused by constant folding of newly generated tensor and shorten multi-graph compilation time, nn.Graph supports multi-graph sharing and offline compilation through dynamic input shape.

## Graph caching through dynamic input shape 
OneFlow's nn.Graph supports enabling dynamic input shape by using the with_dynamic_input_shape() decorator. This allows nn.Graph to automatically determine the graph shape at runtime based on the size of the input tensor.

nn.Graph can recompile each new shape size and the compiled result is cached, and the compiled result can be directly reused when the same shape is inputted. Multiple cached compiled graphs support memory sharing. The default number of cached graphs is 10, which can be configured via the size parameter.

### Define graph (with dynamic input shape) 
```python
import oneflow as flow
class LinearGraph(flow.nn.Graph):
    # [New] use this decorator to enable dynamic input shape
    @flow.nn.Graph.with_dynamic_input_shape()
    def __init__(self):
        super().__init__()
        self.my_linear = flow.nn.Linear(3, 8, False)

    def build(self, x):
        return self.my_linear(x)
```
### Initialize and call graph (with dynamic input shape) 
```python
linear_g = LinearGraph()

# x_with_shape0 and x_with_shape1 can have different shapes
linear_g(x_with_shape0)
linear_g(x_with_shape1)
```

### Configure cache size
The multi-graph caching mechanism supports setting the cache size, and the default cache size is 10.

```python
# [New] config cache size with the size parameter
class LinearGraph(flow.nn.Graph):
    # [New] enable dynamic input shape and config cache size by using with_dynamic_input_shape()
    @flow.nn.Graph.with_dynamic_input_shape(size=8)
    def __init__(self):
        super().__init__()
        self.my_linear = flow.nn.Linear(3, 8, False)

    def build(self, x):
        return self.my_linear(x)
```

## Save and load compiled graphs with dynamic input shape
OneFlow's nn.Graph supports saving and loading compiled graphs, and the loading can be executed directly without compiling. This makes it possible to obtain the state dictionary of compiled graphs, and thus the graphs can be reloaded for future use.
### Save compiled graphs
```python
class LinearGraph(flow.nn.Graph):
    @flow.nn.Graph.with_dynamic_input_shape()
    def __init__(self):
        # [New] enable get runtime_state_dict
        super().__init__(enable_get_runtime_state_dict=True)
        self.my_linear = flow.nn.Linear(3, 8, False)

    def build(self, x):
        return self.my_linear(x)

linear_g = LinearGraph()

# call graph
linear_g(x_with_shape0)
linear_g(x_with_shape1)

# [New] save the compiled graph (with dynamic input shape)
state_dict = linear_g.runtime_state_dict()
flow.save(state_dict, filename)
```

### Load compiled graphs
```python
linear_g = LinearGraph()

state_dict = flow.load(filename)
# [New] load the compiled graph (with dynamic input shape)
linear_g.load_runtime_state_dict(state_dict)

# call graph
linear_g(x_with_shape0)
linear_g(x_with_shape1)
```

