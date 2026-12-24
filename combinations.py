from sklearn import model_selection



class CombinationGenerator:
    _current_index: int = 0
    _param_combination: list

    def __call__(self):
        return self._param_combination

    def __getitem__(self, index: int):
        return self._param_combination[index]

    def __iter__(self):
        return self

    def __len__(self) -> int:
        return len(self._param_combination)
    
    def __next__(self):
        """
        Returns the next item specified by the self._current_index
        """
        # Raise error if the self._param_combination is empty
        if self.is_empty():
            raise Exception("Parameter list is not initialized!")

        if self._current_index >= len(self._param_combination):
            raise StopIteration

        next_item = self._param_combination[self._current_index]
        self._current_index += 1

        return next_item

    def is_empty(self) -> bool:
        return len(self._param_combination) == 0
    
    def generate_combination(self, **kwargs):
        """
        This converts the data params passed into arrays of params that have different combinations.
        """
        self._param_combination = list(model_selection.ParameterGrid(kwargs))

    def reset(self):
        """
        Resets self._current_index.

        AVOID USING IN LOOPS
        """
        self._current_index = 0
