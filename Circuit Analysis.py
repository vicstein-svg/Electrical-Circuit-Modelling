#Circuit Analysis

from math import *
import numpy as np

class Resistor:
    def __init__(self, name: str, nodA: int, nodB: int, R: float):
        self.name = name
        self.nodA = nodA
        self.nodB = nodB
        self.R = R
    
    # Calculate conductance
    def cond(self):
        if self.R == 0:
            raise ValueError("Resistance cannot be zero")
        return 1 / self.R
    
    def current(self, V: list[float], verbose=False) -> float | str:
        """
        Calculates the current through the resistor

        Parameters:
            V: A list containing all the nodal voltages.
            verbose: Determines whether a printed output will be displayed,
            for debugging.

        Preconditions:
            - The index of nodA is smaller than nodB
            - The current is assumed to flow from nodA to nodB

        Examples:
            >>> R1 = Resistor('R1', 1, 2, 1000)
            >>> R1.current([10,20])
            0.01
        """
        
        current_val = (V[self.nodA]-V[self.nodB])/self.R

        if verbose:
            print(f"I{self.nodA}{self.nodB} = {current_val}")
        return current_val

class VoltageSource:
    def __init__(self, name: str, nodA: int, nodB: int, V: float):
        self.name = name
        self.nodA = nodA
        self.nodB = nodB
        self.V = V

class CurrentSource:
    def __init__(self, name: str, nodA: int, nodB: int, I: float):
        self.name = name
        self.nodA = nodA
        self.nodB = nodB
        self.I = I

R1 = Resistor('R1', 1, 2, 890)
R2 = Resistor('R2', 2, 0, 3300)
R3 = Resistor('R3', 2, 3, 1100)
R4 = Resistor('R4', 3, 0, 5300)
VS1 = VoltageSource('VS1', 1, 0, 12)
CS1 = CurrentSource('CS1', 3, 1, 0.008)

components = [R1, R2, R3, VS1, CS1, R4]

def solve_V_nodal(components: list[object]) -> list[float]:

    # Containing all nodes
    nodal_list = []
    # Containing all voltage sources
    vs_list = []

    # Dictionary to map sources/nodes to their row index in the matrix
    dt_unknowns = dict()
        
    for comp in components:
        if isinstance(comp, VoltageSource):
            vs_list.append(comp)
        node_pair = (comp.nodA, comp.nodB)
        for node in node_pair:
            if node not in nodal_list and node != 0:
                nodal_list.append(node)
    nodal_list.sort()

    for i, k in enumerate(nodal_list):
        dt_unknowns[k] = i

    for i, k in enumerate(vs_list):
        dt_unknowns[k] = i+len(nodal_list)

    size = len(dt_unknowns) 

    # Value after KCL or voltage drop across two nodes
    result = [0 for _ in range(size)]

    # Coefficients for each of V1, V2, ..., IVS1, IVS2, ...
    # Matrix rows go in the order N1, N2, N3, ..., VS1, VS2...
    coefficients = [[0 for _ in range(size)] for _ in range(size)]

    for comp in components:
        # Retrieving index of node to modify values in matrix
        if comp.nodA != 0:
            A = dt_unknowns[comp.nodA]
        if comp.nodB != 0:
            B = dt_unknowns[comp.nodB]

        if isinstance(comp, Resistor):
            # Using conductance
            G = comp.cond()
            if comp.nodA != 0 and comp.nodB != 0:
                # Current leaving node is positive
                coefficients[A][A] += G
                coefficients[B][B] += G
                coefficients[A][B] -= G
                coefficients[B][A] -= G
            if comp.nodA != 0 and comp.nodB == 0:
                coefficients[A][A] += G
            if comp.nodB != 0 and comp.nodA == 0:
                coefficients[B][B] += G
                
        if isinstance(comp, VoltageSource):
            # Retrieving index of the voltage source
            v_index = dt_unknowns[comp]
            # Expressing the voltage difference between Nodes A and B as V
            result[v_index] = comp.V

            #If both nodes are not zero, then V_A - V_B = V

            if comp.nodA != 0:
                # For voltage equation
                coefficients[v_index][A] = 1
                
                # For KCL, current through VS is unknown, call it IVS
                coefficients[A][v_index] = -1

            if comp.nodB != 0:
                # For voltage equation
                coefficients[v_index][B] = -1
                
                # For KCL, current through VS is unknown, call it IVS
                coefficients[B][v_index] = 1
        
        if isinstance(comp, CurrentSource):
            I = comp.I

            # Modifying the result to account for KCL
            if comp.nodA != 0:
                # Current is leaving however this value is moved to the other
                # side of the eqn, hence negative
                i = dt_unknowns[comp.nodA]
                result[i] += -I 

            if comp.nodB != 0:
                i = dt_unknowns[comp.nodB]
                result[i] += I
    
    #TESTING
    """
    print(dt_unknowns)
    print(coefficients)
    print(result)
    """
    #Solving for nodal voltages by using inverse matrix
    x = np.linalg.solve(np.array(coefficients), np.array(result))

    x_clean = [round(float(v), 6) for v in x]

    v_nodes = [0]
    #List of all the nodal voltages: V0, V1, V2, V3, ...
    v_nodes.extend(x_clean[0:len(nodal_list)])

    return v_nodes


print(solve_V_nodal(components))

   

    

    