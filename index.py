from typing import Tuple, List, TypedDict, Literal
import math
import copy


ActivationName = Literal["linear", "relu", "sigmoid", "softmax"]
LossName = Literal["mse", "binary_cross_entropy", "categorical_cross_entropy"]


class FromNode(TypedDict):
    index: int
    ratio: float
    grad: float


class Node(TypedDict):
    from_node: List[FromNode]
    bias: float


class Layer(TypedDict):
    layers: List["Node"]
    act: ActivationName


class Activation:
    @staticmethod
    def linear(x: float) -> float:
        return x

    @staticmethod
    def reLU(x: float) -> float:
        return max(0, x)

    @staticmethod
    def sigmoid(x: float) -> float:
        return 1 / (1 + math.exp(-x))

    @staticmethod
    def softmax(x_list: List[float]) -> List[float]:
        max_x = max(x_list)  # 減去最大值，避免 overflow
        exp_vals = [math.exp(x - max_x) for x in x_list]
        total = sum(exp_vals)
        return [v / total for v in exp_vals]


class Loss:
    @staticmethod
    def mse(*, expects: Tuple[float, ...], outputs: List[float]) -> float:
        if len(expects) != len(outputs):
            raise ValueError("expects and outputs must have the same length")

        loss = sum((e - o) ** 2 for e, o in zip(expects, outputs)) / len(expects)
        return loss

    @staticmethod
    def binary_cross_entropy(
        *, expects: Tuple[float, ...], outputs: List[float]
    ) -> float:
        if len(expects) != len(outputs):
            raise ValueError("expects and outputs must have the same length")

        length = 1 if len(expects) > 1 else len(expects)

        loss = (
            -sum(
                e * math.log(o) + (1 - e) * math.log(1 - o)
                for e, o in zip(expects, outputs)
            )
            / length
        )
        return loss

    @staticmethod
    def categorical_cross_entropy(
        *, expects: Tuple[float, ...], outputs: List[float]
    ) -> float:
        if len(expects) != len(outputs):
            raise ValueError("expects and outputs must have the same length")

        loss = -sum(e * math.log(o) for e, o in zip(expects, outputs))
        return loss


class Network:
    def __init__(
        self,
        *,
        layers: List[Layer],
        loss: LossName,
        learning_rate: float,
    ):
        self.inputs: Tuple[float, ...] = tuple()
        self.outputs: List[float] = []
        self.expects: Tuple[float, ...] = tuple()
        self.results_list: List[List[float]] = []
        self.loss = loss
        self.layers = layers
        self.original_layers = copy.deepcopy(layers)
        self.total_loss: float = 0

        self.learning_rate = learning_rate

    def set_inputs(self, *, inputs: Tuple[float, float]) -> None:
        self.inputs = inputs

    def forward(
        self,
    ) -> None:
        results = list(self.inputs)

        for layer in self.layers:
            # 計算每個 node
            z_values: List[float] = [
                sum(
                    results[from_node["index"]] * from_node["ratio"]
                    for from_node in node["from_node"]
                )
                + node["bias"]
                for node in layer["layers"]
            ]

            if layer["act"] != "softmax":
                if layer["act"] == "linear":
                    activation_fn = Activation.linear
                elif layer["act"] == "relu":
                    activation_fn = Activation.reLU
                elif layer["act"] == "sigmoid":
                    activation_fn = Activation.sigmoid
                else:
                    raise ValueError(f"Unsupported activation function: {layer['act']}")

                tmpResult = [activation_fn(z) for z in z_values]

            elif layer["act"] == "softmax":
                tmpResult = Activation.softmax(z_values)

            else:
                tmpResult = z_values

            results = tmpResult
            self.results_list.append(results)

        self.outputs = self.results_list[-1]

        if self.loss == "mse":
            self.total_loss = Loss.mse(expects=self.expects, outputs=self.outputs)
        elif self.loss == "binary_cross_entropy":
            self.total_loss = Loss.binary_cross_entropy(
                expects=self.expects, outputs=self.outputs
            )
        elif self.loss == "categorical_cross_entropy":
            self.total_loss = Loss.categorical_cross_entropy(
                expects=self.expects, outputs=self.outputs
            )
        else:
            raise ValueError(f"Unsupported loss function: {self.loss}")

    def set_loss(self, loss: float) -> None:
        self.total_loss = loss

    def set_expects(self, expects: Tuple[float, ...]) -> None:
        self.expects = expects

    def reset(self) -> None:
        self.inputs = tuple()
        self.outputs = []
        self.expects = tuple()
        self.results_list = []
        self.layers = copy.deepcopy(self.original_layers)

    def backward(self):
        for i in range(len(self.layers)):
            layer_index = len(self.layers) - 1 - i
            if i == 0:
                # 輸出層
                for j in range(len(self.layers[layer_index]["layers"])):
                    delta = 0.0

                    if self.loss == "mse":
                        if self.layers[layer_index]["act"] == "linear":
                            delta = self.outputs[j] - self.expects[j]
                        if self.layers[layer_index]["act"] == "sigmoid":
                            delta = self.outputs[j] - self.expects[j] * self.outputs[
                                j
                            ] * (1 - self.outputs[j])

                    elif self.loss == "binary_cross_entropy":
                        if self.layers[layer_index]["act"] == "sigmoid":
                            delta = self.outputs[j] - self.expects[j]

                    for k in range(
                        len(self.layers[layer_index]["layers"][j]["from_node"])
                    ):
                        net_h_o = self.results_list[layer_index - 1][k]
                        grad = delta * net_h_o

                        self.layers[layer_index]["layers"][j]["from_node"][k][
                            "grad"
                        ] = grad

                    old_b = self.layers[layer_index]["layers"][j]["bias"]
                    new_b = old_b - self.learning_rate * delta

                    self.layers[layer_index]["layers"][j]["bias"] = new_b

            else:
                # 隱藏層
                activation_str = self.layers[layer_index]["act"]
                for j in range(len(self.layers[layer_index]["layers"])):

                    e_total = 0

                    # 下一層有幾個 node 就 loop 幾次
                    for next_i, next_node in enumerate(
                        self.layers[layer_index + 1]["layers"]
                    ):
                        w_old = next_node["from_node"][j]["ratio"]
                        out = self.outputs[next_i]  # 下一層 node 的 output
                        expect = self.expects[next_i]

                        # 下一層 delta_k
                        next_act = self.layers[layer_index + 1]["act"]
                        if next_act == "linear":
                            delta_k = out - expect

                        elif next_act == "sigmoid":
                            if self.loss == "binary_cross_entropy":
                                delta_k = out - expect
                            else:
                                delta_k = (out - expect) * out * (1 - out)

                        else:
                            raise ValueError("Unsupported next layer activation")

                        e_total += delta_k * w_old

                    out_h = self.results_list[layer_index][j]

                    if activation_str == "linear":
                        delta_h = e_total  # derivative = 1
                    elif activation_str == "relu":
                        delta_h = e_total * (
                            1.0 if out_h > 0 else 0.0
                        )  # ReLU derivative
                    else:
                        raise ValueError("Unsupported hidden activation")

                    # 更新梯度
                    for k in range(
                        len(self.layers[layer_index]["layers"][j]["from_node"])
                    ):
                        x_input = self.inputs[k]
                        grad = delta_h * x_input
                        self.layers[layer_index]["layers"][j]["from_node"][k][
                            "grad"
                        ] = grad

                    old_b = self.layers[layer_index]["layers"][j]["bias"]
                    new_b = old_b - self.learning_rate * delta_h
                    self.layers[layer_index]["layers"][j]["bias"] = new_b

    def zero_grad(self):
        for i in range(len(self.layers)):
            for j in range(len(self.layers[i]["layers"])):
                for k in range(len(self.layers[i]["layers"][j]["from_node"])):
                    g = self.layers[i]["layers"][j]["from_node"][k]["grad"]
                    if g != 0:
                        new_w = (
                            self.layers[i]["layers"][j]["from_node"][k]["ratio"]
                            - self.learning_rate * g
                        )
                        self.layers[i]["layers"][j]["from_node"][k]["ratio"] = new_w
                        self.layers[i]["layers"][j]["from_node"][k]["grad"] = 0

                    # print(self.layers[i]["layers"][j]["from_node"][k])
            # print(self.layers[i]["layers"])
        # print(len(self.layers))


def main():
    # model1
    nn1 = Network(
        loss="mse",
        learning_rate=0.01,
        layers=[
            {
                "act": "relu",
                "layers": [
                    {
                        "from_node": [
                            {"index": 0, "ratio": 0.5, "grad": 0},
                            {"index": 1, "ratio": 0.2, "grad": 0},
                        ],
                        "bias": 0.3,
                    },
                    {
                        "from_node": [
                            {"index": 0, "ratio": 0.6, "grad": 0},
                            {"index": 1, "ratio": -0.6, "grad": 0},
                        ],
                        "bias": 0.25,
                    },
                ],
            },
            {
                "act": "linear",
                "layers": [
                    {
                        "from_node": [
                            {"index": 0, "ratio": 0.8, "grad": 0},
                            {"index": 1, "ratio": -0.5, "grad": 0},
                        ],
                        "bias": 0.6,
                    },
                ],
            },
            {
                "act": "linear",
                "layers": [
                    {
                        "from_node": [
                            {"index": 0, "ratio": 0.6, "grad": 0},
                        ],
                        "bias": 0.4,
                    },
                    {
                        "from_node": [
                            {"index": 0, "ratio": -0.3, "grad": 0},
                        ],
                        "bias": 0.75,
                    },
                ],
            },
        ],
    )

    # model2
    nn2 = Network(
        loss="binary_cross_entropy",
        learning_rate=0.1,
        layers=[
            {
                "act": "relu",
                "layers": [
                    {
                        "from_node": [
                            {"index": 0, "ratio": 0.5, "grad": 0},
                            {"index": 1, "ratio": 0.2, "grad": 0},
                        ],
                        "bias": 0.3,
                    },
                    {
                        "from_node": [
                            {"index": 0, "ratio": 0.6, "grad": 0},
                            {"index": 1, "ratio": -0.6, "grad": 0},
                        ],
                        "bias": 0.25,
                    },
                ],
            },
            {
                "act": "sigmoid",
                "layers": [
                    {
                        "from_node": [
                            {"index": 0, "ratio": 0.8, "grad": 0},
                            {"index": 1, "ratio": 0.4, "grad": 0},
                        ],
                        "bias": -0.5,
                    },
                ],
            },
        ],
    )

    # task1
    print("------ model1 ------")
    nn1.set_inputs(inputs=(1.5, 0.5))
    nn1.set_expects(expects=(0.8, 1))
    nn1.forward()
    nn1.backward()
    nn1.zero_grad()
    for i in range(len(nn1.layers)):
        print(f"Layer {i}")
        ratios_per_node = [
            [fn["ratio"] for fn in node["from_node"]]
            for node in nn1.layers[i]["layers"]
        ]
        print(ratios_per_node)
        print([node["bias"] for node in nn1.layers[i]["layers"]])

    nn1.reset()
    nn1.set_inputs(inputs=(1.5, 0.5))
    nn1.set_expects(expects=(0.8, 1))

    for _ in range(1000):
        nn1.forward()
        nn1.backward()
        nn1.zero_grad()
    print("Total Loss:", nn1.total_loss)

    # task2
    print("------ model2 ------")
    nn2.set_inputs(inputs=(0.75, 1.25))
    nn2.set_expects(expects=(1,))
    nn2.forward()
    nn2.backward()
    nn2.zero_grad()
    for i in range(len(nn2.layers)):
        print(f"Layer {i}")
        ratios_per_node = [
            [fn["ratio"] for fn in node["from_node"]]
            for node in nn2.layers[i]["layers"]
        ]
        print(ratios_per_node)
        print([node["bias"] for node in nn2.layers[i]["layers"]])

    nn2.reset()
    nn2.set_inputs(inputs=(0.75, 1.25))
    nn2.set_expects(expects=(1,))

    for _ in range(1000):
        nn2.forward()
        nn2.backward()
        nn2.zero_grad()
    print("Total Loss:", nn2.total_loss)


if __name__ == "__main__":
    main()
