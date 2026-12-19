import random
import math


def sigmoid(x):
    if x >= 0:
        return 1 / (1 + math.exp(-4.9 * x))
    else:
        exp_x = math.exp(4.9 * x)
        return exp_x / (1 + exp_x)

class InnovationTracker:
    """
    Global counter shared by the whole population. Every time a NEW kind of
    connection is created anywhere (same in-node, same out-node), it gets
    the same innovation number, even if it happened in two different birds'
    genomes independently. We look it up in `seen` so we never hand out two
    different numbers for the same structural mutation in one generation.
    """
    def __init__(self):
        self.counter = 0
        self.seen = {}  # (in_node_id, out_node_id) -> innovation number

    def get_innovation(self, in_node, out_node):
        key = (in_node, out_node)
        if key not in self.seen:
            self.seen[key] = self.counter
            self.counter += 1
        return self.seen[key]


class NodeGene:
    def __init__(self, node_id, node_type):
        self.id = node_id
        self.type = node_type  # "input", "output", or "hidden"

    def __repr__(self):
        return f"Node({self.id}, {self.type})"


class ConnectionGene:
    def __init__(self, in_node, out_node, weight, enabled, innovation):
        self.in_node = in_node
        self.out_node = out_node
        self.weight = weight
        self.enabled = enabled
        self.innovation = innovation

    def __repr__(self):
        state = "on" if self.enabled else "off"
        return f"Conn({self.in_node}->{self.out_node}, w={self.weight:.2f}, {state}, innov={self.innovation})"


class Genome:
    def __init__(self, num_inputs, num_outputs, innovation_tracker):
        self.innovation_tracker = innovation_tracker
        self.nodes = {}        # node_id -> NodeGene
        self.connections = []  # list of ConnectionGene
        self.fitness = 0

        # input nodes: ids 0..num_inputs-1
        for i in range(num_inputs):
            self.nodes[i] = NodeGene(i, "input")

        # output nodes: ids right after the inputs
        for i in range(num_outputs):
            node_id = num_inputs + i
            self.nodes[node_id] = NodeGene(node_id, "output")

        self.next_node_id = num_inputs + num_outputs

        # start fully connected: every input wired to every output,
        # like NEAT's "initial_connection = full"
        for in_node in range(num_inputs):
            for out_node in range(num_inputs, num_inputs + num_outputs):
                innov = self.innovation_tracker.get_innovation(in_node, out_node)
                weight = random.uniform(-1, 1)
                self.connections.append(
                    ConnectionGene(in_node, out_node, weight, True, innov)
                )

    def activate(self, input_values):
        """
        Feed a list of input numbers in, get a list of output numbers out.
        This is the network "thinking" -- equivalent to net.activate(...)
        in neat-python.
        """
        # node_values holds every node's computed value for THIS activation.
        # We seed it with the inputs directly (inputs don't need computing,
        # they're given to us) and let hidden/output nodes fill in as we
        # recursively ask for them below.
        self.node_values = {}
        for i, val in enumerate(input_values):
            self.node_values[i] = val

        output_ids = [n.id for n in self.nodes.values() if n.type == "output"]
        return [self._compute_node(node_id) for node_id in output_ids]

    def _compute_node(self, node_id):
        # already known? (either an input, or we already computed it earlier
        # in this same activation) -- just return it, don't redo the work
        if node_id in self.node_values:
            return self.node_values[node_id]

        # find every enabled connection that feeds INTO this node
        incoming = [c for c in self.connections
                    if c.out_node == node_id and c.enabled]

        total = 0.0
        for conn in incoming:
            # recursively make sure the node feeding us already has a value
            in_value = self._compute_node(conn.in_node)
            total += in_value * conn.weight

        result = sigmoid(total)
        self.node_values[node_id] = result  # cache it
        return result

    def creates_cycle(self, in_node, out_node):
        """
        Would adding a connection in_node -> out_node create a loop?
        We check: starting from out_node, can we already reach in_node by
        following existing connections forward? If yes, adding this new
        connection would close a loop (in_node -> out_node -> ... -> in_node).
        """
        if in_node == out_node:
            return True

        visited = set()
        to_visit = [out_node]
        while to_visit:
            node = to_visit.pop()
            if node == in_node:
                return True
            if node in visited:
                continue
            visited.add(node)
            for conn in self.connections:
                if conn.in_node == node:
                    to_visit.append(conn.out_node)
        return False

    def mutate_add_connection(self, innovation_tracker, attempts=20):
        """Try a handful of random node pairs; wire the first valid one."""
        node_ids = list(self.nodes.keys())

        for _ in range(attempts):
            in_node = random.choice(node_ids)
            out_node = random.choice(node_ids)

            if self.nodes[out_node].type == "input":
                continue  # nothing may feed INTO an input node
            if self.nodes[in_node].type == "output":
                continue  # outputs are dead ends, nothing flows OUT of them
            if in_node == out_node:
                continue  # no self-loops

            already_exists = any(
                c.in_node == in_node and c.out_node == out_node
                for c in self.connections
            )
            if already_exists:
                continue

            if self.creates_cycle(in_node, out_node):
                continue

            innov = innovation_tracker.get_innovation(in_node, out_node)
            weight = random.uniform(-1, 1)
            self.connections.append(
                ConnectionGene(in_node, out_node, weight, True, innov)
            )
            return True

        return False  # gave up after `attempts` tries, network too dense/small

    def mutate_add_node(self, innovation_tracker):
        """Split an existing connection in half with a brand-new hidden node."""
        enabled = [c for c in self.connections if c.enabled]
        if not enabled:
            return False

        old_conn = random.choice(enabled)
        old_conn.enabled = False  # keep the gene (history), just switch it off

        new_node_id = self.next_node_id
        self.next_node_id += 1
        self.nodes[new_node_id] = NodeGene(new_node_id, "hidden")

        # in_node -> new_node, weight 1.0 so it just passes the signal through
        innov_a = innovation_tracker.get_innovation(old_conn.in_node, new_node_id)
        self.connections.append(
            ConnectionGene(old_conn.in_node, new_node_id, 1.0, True, innov_a)
        )

        # new_node -> out_node, reuses the OLD weight so the network's
        # behavior barely changes the moment this mutation happens --
        # it only starts drifting from subsequent weight mutations
        innov_b = innovation_tracker.get_innovation(new_node_id, old_conn.out_node)
        self.connections.append(
            ConnectionGene(new_node_id, old_conn.out_node, old_conn.weight, True, innov_b)
        )
        return True

    def mutate_weights(self, mutate_rate=0.8, replace_rate=0.1, power=0.5):
        for conn in self.connections:
            if random.random() < mutate_rate:
                if random.random() < replace_rate:
                    conn.weight = random.uniform(-1, 1)  # throw it out, start fresh
                else:
                    conn.weight += random.uniform(-power, power)  # small nudge
                    conn.weight = max(-30, min(30, conn.weight))  # clamp

    def mutate(self, innovation_tracker, weight_mutate_rate=0.8,
               weight_replace_rate=0.1, weight_mutate_power=0.5,
               add_conn_prob=0.5, add_node_prob=0.2):
        self.mutate_weights(weight_mutate_rate, weight_replace_rate, weight_mutate_power)
        if random.random() < add_conn_prob:
            self.mutate_add_connection(innovation_tracker)
        if random.random() < add_node_prob:
            self.mutate_add_node(innovation_tracker)


def crossover(parent1, parent2, innovation_tracker):
    """
    Breed a child genome from two parents, matching genes up by their
    innovation number. `parent1` is treated as the "primary" (fitter) parent
    for any gene parent2 doesn't have.
    """
    if parent1.fitness < parent2.fitness:
        parent1, parent2 = parent2, parent1  # parent1 is now the fitter (or tied) one

    # look parent2's connections up by innovation number instead of scanning
    # the whole list every time -- much faster for bigger genomes
    parent2_by_innov = {c.innovation: c for c in parent2.connections}

    # build a blank genome by hand (skip __init__, which would auto-wire a
    # brand new full-connection network -- we don't want that here)
    child = Genome.__new__(Genome)
    child.innovation_tracker = innovation_tracker
    child.nodes = {}
    child.connections = []
    child.fitness = 0

    for conn1 in parent1.connections:
        conn2 = parent2_by_innov.get(conn1.innovation)

        if conn2 is not None:
            # MATCHING gene: both parents have it -> pick either one at random
            chosen = random.choice([conn1, conn2])
            enabled = True
            if not conn1.enabled or not conn2.enabled:
                # if either parent had it switched off, there's a good chance
                # the child inherits it switched off too (classic NEAT rule)
                enabled = random.random() > 0.75
            new_conn = ConnectionGene(
                chosen.in_node, chosen.out_node, chosen.weight, enabled, chosen.innovation
            )
        else:
            # DISJOINT/EXCESS gene: only parent1 (the fitter parent) has it
            # -> just take it as-is
            new_conn = ConnectionGene(
                conn1.in_node, conn1.out_node, conn1.weight, conn1.enabled, conn1.innovation
            )

        child.connections.append(new_conn)

        # make sure the child actually HAS node genes for both ends of this
        # connection (copy the node's type from whichever parent has it)
        for node_id in (new_conn.in_node, new_conn.out_node):
            if node_id not in child.nodes:
                if node_id in parent1.nodes:
                    node_type = parent1.nodes[node_id].type
                else:
                    node_type = parent2.nodes[node_id].type
                child.nodes[node_id] = NodeGene(node_id, node_type)

    child.next_node_id = max(child.nodes.keys()) + 1 if child.nodes else 0
    return child


def genome_distance(genome1, genome2, disjoint_coefficient=1.0, weight_coefficient=0.5):
    """
    How structurally different are two genomes? Used to decide whether they
    belong in the same species. Two ingredients:
      - disjoint genes: innovation numbers one genome has that the other
        doesn't -- a rough measure of "how differently shaped" they are
      - weight difference: for genes BOTH share, how far apart are the
        weights on average -- captures fine-tuning differences too
    """
    innov1 = {c.innovation: c for c in genome1.connections}
    innov2 = {c.innovation: c for c in genome2.connections}

    matching = set(innov1) & set(innov2)
    all_innovations = set(innov1) | set(innov2)
    disjoint = len(all_innovations) - len(matching)

    if matching:
        weight_diff = sum(
            abs(innov1[i].weight - innov2[i].weight) for i in matching
        ) / len(matching)
    else:
        weight_diff = 0.0

    # normalize by genome size so a big network isn't unfairly judged
    # "more different" just because it has more genes overall
    n = max(len(genome1.connections), len(genome2.connections), 1)

    return (disjoint_coefficient * disjoint) / n + weight_coefficient * weight_diff


class Species:
    def __init__(self, representative):
        self.representative = representative  # genome new members get compared against
        self.members = [representative]


class Population:
    """
    Owns a batch of genomes across generations. You evaluate their fitness
    yourself (by running them in your game), then call `reproduce()` to
    breed the next generation from the best performers. This is the
    from-scratch equivalent of neat-python's `neat.Population`.
    """
    def __init__(self, size, num_inputs, num_outputs):
        self.size = size
        self.innovation_tracker = InnovationTracker()
        self.genomes = [
            Genome(num_inputs, num_outputs, self.innovation_tracker)
            for _ in range(size)
        ]
        self.generation = 0
        self.species = []

    def speciate(self, compatibility_threshold=3.0):
        # start each existing species empty, but keep its representative
        # from last generation so genomes are compared against a stable point
        for species in self.species:
            species.members = []

        for genome in self.genomes:
            placed = False
            for species in self.species:
                if genome_distance(genome, species.representative) < compatibility_threshold:
                    species.members.append(genome)
                    placed = True
                    break
            if not placed:
                self.species.append(Species(genome))

        # drop species nobody landed in this round
        self.species = [s for s in self.species if s.members]

        # pick a fresh random representative per species for NEXT generation's comparisons
        for species in self.species:
            species.representative = random.choice(species.members)

    def reproduce(self, compatibility_threshold=3.0, survival_rate=0.2, elitism_per_species=1):
        self.speciate(compatibility_threshold)

        # "adjusted fitness" = this species' average fitness. Using the
        # AVERAGE (not best) means a species can't win just by having one
        # lucky genome -- and dividing reproduction slots by this means no
        # single species can swallow the whole next generation.
        species_avg_fitness = {
            id(s): sum(g.fitness for g in s.members) / len(s.members)
            for s in self.species
        }
        total_avg_fitness = sum(species_avg_fitness.values())

        next_gen = []

        for species in self.species:
            species.members.sort(key=lambda g: g.fitness, reverse=True)

            if total_avg_fitness > 0:
                share = species_avg_fitness[id(species)] / total_avg_fitness
            else:
                share = 1 / len(self.species)  # everyone's fitness is 0 -> split evenly
            num_offspring = max(1, round(share * self.size))

            # only the better half (ish) of THIS species gets to be a parent
            cutoff = max(1, int(len(species.members) * survival_rate))
            survivors = species.members[:cutoff]

            # carry the species' own best genome forward untouched
            for elite in species.members[:elitism_per_species]:
                if len(next_gen) < self.size:
                    next_gen.append(elite)

            while len(next_gen) < self.size and num_offspring > 0:
                parent1 = random.choice(survivors)
                parent2 = random.choice(survivors)
                child = crossover(parent1, parent2, self.innovation_tracker)
                child.mutate(self.innovation_tracker)
                next_gen.append(child)
                num_offspring -= 1

        # rounding the per-species shares can leave us short -- top up by
        # breeding from the population as a whole
        while len(next_gen) < self.size:
            parent1 = random.choice(self.genomes)
            parent2 = random.choice(self.genomes)
            child = crossover(parent1, parent2, self.innovation_tracker)
            child.mutate(self.innovation_tracker)
            next_gen.append(child)

        self.genomes = next_gen[:self.size]
        self.generation += 1