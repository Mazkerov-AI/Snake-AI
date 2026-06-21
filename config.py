class Config:
    def __init__(self):
        # Game
        self.CELL = 20
        self.GRID = 20
        self.WIDTH = 400
        self.HEIGHT = 400

        # Training
        self.NUM_EPISODES = 1000
        self.BATCH_SIZE = 512
        self.LEARNING_RATE = 0.0005
        self.GAMMA = 0.95
        self.EPSILON_START = 1.0
        self.EPSILON_END = 0.01
        self.EPSILON_DECAY = 200000
        self.TARGET_UPDATE = 500
        self.BUFFER_CAPACITY = 500000
        self.EARLY_STOPPING_REWARD = 50000
        self.SAVE_EVERY = 50
        self.TEST_INTERVAL = 500

        # Network type: "mlp" or "conv"
        self.NETWORK_TYPE = "mlp"

        # MLP (26 inputs, 2 hidden layers, 3 outputs)
        self.MLP_INPUT = 26
        self.MLP_HIDDEN = 1024
        self.MLP_HIDDEN2 = 512
        self.MLP_OUTPUT = 3

        # Conv (full grid, 4 outputs)
        self.CONV1 = 16
        self.CONV2 = 32
        self.CONV3 = 32
        self.FC1 = 128
        self.FC2 = 4

        # Graph
        self.GRAPH_WIDTH = 400
        self.GRAPH_HEIGHT = 400

        # Visualization
        self.VISUALIZE_ACTIVATIONS = True
        self.VISUALIZE_INTERVAL = 50
        self.VISUALIZE_SIZE = 2

    def __repr__(self):
        items = [f"{k}={v}" for k, v in self.__dict__.items()]
        return f"Config({', '.join(items)})"