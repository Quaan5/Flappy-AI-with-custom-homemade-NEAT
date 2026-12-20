import math
import random

import pytest

from custom_neat import (
    Genome,
    InnovationTracker,
    NodeGene,
    Population,
    crossover,
    sigmoid,
)
from fitness import fitness_delta


def test_genome_initializes_full_input_to_output_connections():
    tracker = InnovationTracker()
    genome = Genome(num_inputs=4, num_outputs=1, innovation_tracker=tracker)

    assert [node.type for node in genome.nodes.values()].count("input") == 4
    assert [node.type for node in genome.nodes.values()].count("output") == 1
    assert len(genome.connections) == 4
    assert len({connection.innovation for connection in genome.connections}) == 4


def test_innovation_tracker_reuses_ids_for_the_same_connection():
    tracker = InnovationTracker()

    first = tracker.get_innovation(1, 4)
    second = tracker.get_innovation(1, 4)
    third = tracker.get_innovation(2, 4)

    assert first == second
    assert third != first
    assert tracker.counter == 2


def test_activation_calculates_weighted_sum_and_sigmoid():
    genome = Genome(num_inputs=2, num_outputs=1, innovation_tracker=InnovationTracker())
    genome.connections[0].weight = 2
    genome.connections[1].weight = -1

    output = genome.activate([1, 3])

    assert output == pytest.approx([sigmoid(-1)])


@pytest.mark.parametrize("inputs", [[1], [1, 2, 3]])
def test_activation_rejects_wrong_number_of_inputs(inputs):
    genome = Genome(num_inputs=2, num_outputs=1, innovation_tracker=InnovationTracker())

    with pytest.raises(ValueError, match="Expected 2 input values"):
        genome.activate(inputs)


def test_add_node_splits_an_enabled_connection(monkeypatch):
    tracker = InnovationTracker()
    genome = Genome(num_inputs=2, num_outputs=1, innovation_tracker=tracker)
    connection = genome.connections[0]
    original_connection_count = len(genome.connections)
    monkeypatch.setattr(random, "choice", lambda options: options[0])

    assert genome.mutate_add_node(tracker)

    assert not connection.enabled
    assert len(genome.connections) == original_connection_count + 2
    assert genome.nodes[genome.next_node_id - 1].type == "hidden"
    assert sum(node.type == "hidden" for node in genome.nodes.values()) == 1


def test_add_connection_adds_a_valid_hidden_node_edge(monkeypatch):
    tracker = InnovationTracker()
    genome = Genome(num_inputs=2, num_outputs=1, innovation_tracker=tracker)
    genome.nodes[3] = NodeGene(3, "hidden")
    genome.next_node_id = 4
    choices = iter([0, 3])
    monkeypatch.setattr(random, "choice", lambda _: next(choices))

    assert genome.mutate_add_connection(tracker, attempts=1)

    assert any(
        connection.in_node == 0 and connection.out_node == 3 for connection in genome.connections
    )


def test_weight_mutation_clamps_large_values(monkeypatch):
    genome = Genome(num_inputs=1, num_outputs=1, innovation_tracker=InnovationTracker())
    genome.connections[0].weight = 29.9
    monkeypatch.setattr(random, "random", lambda: 0.0)
    monkeypatch.setattr(random, "uniform", lambda _lower, upper: upper)

    genome.mutate_weights(mutate_rate=1, replace_rate=0, power=2)

    assert genome.connections[0].weight == 30


def test_crossover_inherits_the_fitter_parent_structure():
    tracker = InnovationTracker()
    fitter = Genome(num_inputs=2, num_outputs=1, innovation_tracker=tracker)
    other = Genome(num_inputs=2, num_outputs=1, innovation_tracker=tracker)
    fitter.fitness = 10
    other.fitness = 1
    assert fitter.mutate_add_node(tracker)

    child = crossover(fitter, other, tracker)

    assert {gene.innovation for gene in child.connections} == {
        gene.innovation for gene in fitter.connections
    }
    assert child.fitness == 0
    assert child.next_node_id == fitter.next_node_id


def test_population_reproduction_preserves_size_and_advances_generation():
    population = Population(size=8, num_inputs=4, num_outputs=1)
    for index, genome in enumerate(population.genomes):
        genome.fitness = float(index)

    population.reproduce()

    assert len(population.genomes) == 8
    assert population.generation == 1
    assert all(len(genome.activate([0, 0, 0, 0])) == 1 for genome in population.genomes)


def test_sigmoid_is_stable_for_large_positive_and_negative_values():
    assert math.isfinite(sigmoid(1000))
    assert math.isfinite(sigmoid(-1000))
    assert sigmoid(1000) > sigmoid(-1000)


@pytest.mark.parametrize(
    ("time_alive", "passed_pipe", "collided", "expected"),
    [
        (1.25, False, False, 1.25),
        (0, True, False, 5),
        (0, False, True, -5),
        (2, True, True, 2),
    ],
)
def test_fitness_delta_applies_survival_pipe_and_collision_values(
    time_alive, passed_pipe, collided, expected
):
    assert (
        fitness_delta(
            time_alive=time_alive,
            passed_pipe=passed_pipe,
            collided=collided,
        )
        == expected
    )
