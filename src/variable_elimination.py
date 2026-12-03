from bayesian_network import build_network


class Factor:
    def __init__(self, variables, table):
        self.variables = variables
        self.table = table

    def __repr__(self):
        return (
            f"Factor(variables={self.variables}, "
            f"entries={len(self.table)})"
        )


def create_factors(network):
    factors = []

    for variable in network.variables:
        scope = [variable] + network.parents[variable]
        table = network.cpts[variable].copy()

        factors.append(Factor(scope, table))

    return factors


def restrict_factor(factor, variable, value):
    if variable not in factor.variables:
        return factor

    index = factor.variables.index(variable)

    new_variables = [
        var for var in factor.variables
        if var != variable
    ]

    new_table = {}

    for assignment, probability in factor.table.items():
        if assignment[index] == value:
            new_assignment = (
                assignment[:index] + assignment[index + 1:]
            )

            new_table[new_assignment] = probability

    return Factor(new_variables, new_table)


def multiply_factors(factor1, factor2):
    new_variables = list(dict.fromkeys(
        factor1.variables + factor2.variables
    ))

    shared_variables = set(
        factor1.variables
    ).intersection(factor2.variables)

    new_table = {}

    for assignment1, probability1 in factor1.table.items():
        values1 = dict(zip(factor1.variables, assignment1))

        for assignment2, probability2 in factor2.table.items():
            values2 = dict(zip(factor2.variables, assignment2))

            if not all(
                values1[var] == values2[var]
                for var in shared_variables
            ):
                continue

            combined_values = {**values1, **values2}

            new_assignment = tuple(
                combined_values[var]
                for var in new_variables
            )

            new_table[new_assignment] = (
                probability1 * probability2
            )

    return Factor(new_variables, new_table)


def sum_out(factor, variable):
    if variable not in factor.variables:
        return factor

    index = factor.variables.index(variable)

    new_variables = [
        var for var in factor.variables
        if var != variable
    ]

    new_table = {}

    for assignment, probability in factor.table.items():
        new_assignment = (
            assignment[:index] + assignment[index + 1:]
        )

        new_table[new_assignment] = (
            new_table.get(new_assignment, 0.0)
            + probability
        )

    return Factor(new_variables, new_table)


def normalize_factor(factor):
    total = sum(factor.table.values())

    if total <= 0:
        raise ValueError(
            "Cannot normalize a zero-probability factor."
        )

    new_table = {
        assignment: probability / total
        for assignment, probability in factor.table.items()
    }

    return Factor(factor.variables, new_table)


def variable_elimination(network, query_variables, evidence):
    factors = create_factors(network)

    # Restrict factors using observed evidence
    for i, factor in enumerate(factors):
        for variable, value in evidence.items():
            factor = restrict_factor(factor, variable, value)

        factors[i] = factor

    # Identify hidden variables
    hidden_variables = [
        variable for variable in network.variables
        if variable not in query_variables
        and variable not in evidence
    ]

    # Eliminate hidden variables
    for variable in hidden_variables:
        relevant_factors = [
            factor for factor in factors
            if variable in factor.variables
        ]

        if not relevant_factors:
            continue

        factors = [
            factor for factor in factors
            if variable not in factor.variables
        ]

        combined = relevant_factors[0]

        for factor in relevant_factors[1:]:
            combined = multiply_factors(combined, factor)

        factors.append(sum_out(combined, variable))

    # Multiply remaining factors
    result = factors[0]

    for factor in factors[1:]:
        result = multiply_factors(result, factor)

    # Normalize the posterior distribution
    return normalize_factor(result)


def map_inference(posterior):
    assignment, probability = max(
        posterior.table.items(),
        key=lambda item: item[1]
    )

    return {
        "assignment": dict(
            zip(posterior.variables, assignment)
        ),
        "probability": probability
    }


if __name__ == "__main__":
    candidate_evidence = {
        3798576: {
            "color_match": False,
            "spatial_match": None
        },
        3798577: {
            "color_match": True,
            "spatial_match": None
        }
    }

    network = build_network(
        [3798576, 3798577],
        candidate_evidence
    )

    evidence = {
        "L": "remove",
        "C": "match"
    }

    posterior = variable_elimination(
        network,
        query_variables=["A", "T"],
        evidence=evidence
    )

    print("Posterior distribution:")

    for assignment, probability in sorted(
        posterior.table.items(),
        key=lambda item: item[1],
        reverse=True
    ):
        print(assignment, round(probability, 6))

    print("\nTotal probability:", sum(posterior.table.values()))

    result = map_inference(posterior)

    print("\nMAP inference result:")
    print(result["assignment"])
    print(f"Probability: {result['probability']:.6f}")