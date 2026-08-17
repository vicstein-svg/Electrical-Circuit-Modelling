import numpy as np
import json

UNIT = {"Resistor": "Ω", "VoltageSource": "V", "CurrentSource": "A"}

class Component:
    """
    Class representing an abstract component in a circuit, connected to nodes
    in a circuit. Can be a passive component or sources.
    """

    def __init__(self, name: str, nodeA: int, nodeB: int):
        """
        Initializes a component with a name and two nodes.

        Parameters:
            name: the name of the component, labelled by the user
            nodeA: the node connected to the positive terminal of the component,
            if any
            nodeB: the node connected to the negative terminal of the componenet,
            if any

        Representation Invariants:
            - nodeA and nodeB must be non-negative integers
        """

        if not (isinstance(nodeA, int) and isinstance(nodeB, int)) \
                or isinstance(nodeA, bool) or isinstance(nodeB, bool):
            raise TypeError("nodeA and nodeB must be integers")
        if nodeA < 0 or nodeB < 0:
            raise ValueError("nodeA and nodeB must be non-negative")
        if nodeA == nodeB:
            raise ValueError(f"{name}: both terminals on node {nodeA}")

        self._name = name
        self._nodeA = nodeA
        self._nodeB = nodeB

    def get_name(self) -> str:
        """Returns the name of the component"""

        return self._name
    
    def get_nodes(self) -> tuple[int, int]:
        """
        Returns the nodes connected to the component. A is on the left 
        (first element), B is on the right (second element).
        """

        return (self._nodeA, self._nodeB)

    def get_value(self) -> float:
        """Returns the value of the component"""
        raise NotImplementedError("Subclasses must implement get_value()")

class ActiveComponent(Component):
    def __init__(self, name: str, nodeA: int, nodeB: int, value: float, phase: float = 0.0):
        super().__init__(name, nodeA, nodeB)
        self._value = value
        self._phase = phase

    def get_value(self) -> float:
        """
        Returns the value of the active component, which could be voltage
        or current            
        """
        return self._value

    def get_phasor(self) -> complex:
        """
        Source value as a complex phasor. Phase in degrees.
        """
        return self._value * np.exp(1j * np.radians(self._phase))

    @property
    def phase(self) -> float:
        """Return phase of source, normalised to the principal angle"""
        return (self._phase + 180) % 360 - 180
    
class PassiveComponent(Component):
    """
    Subclass of Component, representing a passive component in a circuit, 
    which encompasses resistors, capacitors, and inductors. 
    """
    def __init__(self, name: str, nodeA: int, nodeB: int, value: float, current: float | None = None):
        """
        Initializes a passive component with a name and two nodes. 
        The component is connected between two nodes in the circuit, node A is
        the positive terminal and node B is the negative terminal.
        """
        super().__init__(name, nodeA, nodeB)
        self._value = value
        self._current = current

    def get_value(self) -> float:
        """
        Returns the value of the passive component, which could be resistance,
        capacitance or inductance.
        """
        return self._value

    # Access current value, use self.current
    @property
    def current(self) -> float | None:           
        """Return the current value"""
        return self._current
    
    # Set current value, use self.current = value
    @current.setter
    def current(self, val: float | None) -> None:
        self._current = val
    
    # To be overriden in the child class
    def get_impedance(self, omega: float = 0.0) -> float:
        """
        Returns the impedance of the component.

        Parameters:
            omega: Angular frequency (radians/sec). Defaults to 0 in DC circuits.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must define get_impedance()"
        )

    def __repr__(self) -> str:
        return f"{self.get_name()}, {self.get_nodes()[0]}->{self.get_nodes()[0]}, {self.get_value()}"

    def __str__(self) -> str:
        """
        Returns a string representation of the passive component.
        """

        # Defining characters for the impedance component (rectangle box)
        edge, mid_top, mid_bottom, space, wire = "|", "‾", "_", " ", "-"

        # Gap between the impedance value and the sides of the box
        gap = 4

        length_box = len(str(self.get_value())) + gap*2

        # gap needed for first and third lines to cleanly centre the box
        prefix = f"{self.get_name()}: ({self.get_nodes()[0]})"
        gap_render = space*len(prefix + wire * length_box) 

        # Constructing box
        box = (f"{gap_render}{edge}{length_box*mid_top}{edge}{gap_render}\n"
        f"{self.get_name()}: ({self.get_nodes()[0]}){wire*length_box}"
        f"{edge}{gap*space}{self.get_value()}{gap*space}{edge}"
        f"{wire*length_box}({self.get_nodes()[1]})\n"
        f"{gap_render}{edge}{length_box*mid_bottom}{edge}{gap_render}\n")

        return box

    def admittance(self, omega: float = 0.0) -> complex:
        z = self.get_impedance(omega)
        if z == 0:
            raise ValueError(f"{self.get_name()}: zero impedance (short circuit)")
        return 1 / z

    def v_drop(self, node_voltages: dict[int, float] | None = None) -> float:
        """
        Returns the voltage drop across the resistor.

        If nodal voltages are known, computes V = V_nodeA - V_nodeB.
        Otherwise, fall back to Ohm's law: V = I * R (requires self.current to be known).

        Preconditions:
            The node voltages dictionary and current are not empty
        """
        nodeA, nodeB = self.get_nodes()

        if node_voltages is not None and nodeA in node_voltages and nodeB in node_voltages:
            return node_voltages[nodeA] - node_voltages[nodeB]

        if self.current is not None:
            return self.current * self.get_impedance()

        raise ValueError(
            f"Cannot compute voltage drop for {self.get_name()}: "
            "neither nodal voltages nor current are known."
        )    

    def calc_current(self, node_voltages: dict[int, float]) -> float:
        """Returns the current flowing through the component given the node
        voltages.

        Parameters:
            node_voltages (list[float]): A list of all the node voltages, where
            the value of index i represents the voltage at node i.
        
        Preconditions:
            The node voltages at node A and node B are not empty.
            The node_voltages dictionary is not empty
        """

        return self.v_drop(node_voltages)/self.get_impedance()
        
class Resistor(PassiveComponent):
    """
    Concrete subclass of PassiveComponent, representing a resistor. 
    """
    def __init__(self, name: str, nodeA: int, nodeB: int, resistance: float):
        """
        Initializes a resistor with a name, two nodes, with a resistance value.
        """
        if resistance <= 0:
            raise ValueError("Resistance must be positive")
        super().__init__(name, nodeA, nodeB, value=resistance, current=None)

    # Access resistance value, use self.resistance
    @property
    def R(self) -> float:
        """Return the resistance value."""
        return self._value

    # Set resistance value, use self.resistance = value
    @R.setter
    def resistance(self, val: float) -> None:
        if val <= 0:
            raise ValueError("Resistance must be positive")
        self._value = val
        self.current = None

    def get_impedance(self, omega: float = 0.0) -> complex:
        return complex(self.R, 0.0)

class Capacitor(PassiveComponent):
    """
    Concrete subclass of PassiveComponent, representing a capacitor.
    """
    def __init__(self, name: str, nodeA: int, nodeB: int, capacitance: float):
        """
        Initialises a Capacitor with a name, two nodes and a capacitance (Farads).

        Preconditions:
            - the capacitance is positive
        """
        super().__init__(name, nodeA, nodeB, value=capacitance)

    @property
    def C(self) -> float:
        """
        Return the capacitance value.
        """
        return self.get_value()

    @C.setter
    def capacitance(self, val: float) -> None:
        """
        Set a capacitance value.
        """
        if val <= 0:
            raise ValueError("capacitance must be positive")
        self._value = val

    def impedance(self, omega: float = 0.0) -> complex:
        """Returns the impedance of a capacitor: Z = 1/jwC. 
        In DC circuits, it is an open circuit. 
        """
        if omega == 0:
            return complex(float("inf"), 0.0)
        return 1 / (1j * omega * self.C)

class Inductor(PassiveComponent):
    """Concrete subclass of Passive Component, representing an inductor."""
    def __init__(self, name: str, nodeA: int, nodeB: int, inductance: float):
        """
        Initialises an instance of an inductor with an inductance (Henries).
        
        Preconditions:
            inductance value is positive
        """
        super().__init__(name, nodeA, nodeB, value=inductance)

    @property
    def L(self) -> float:
        """
        Returns the inductance.
        """
        return self.get_value()

    @L.setter
    def L(self, val: float) -> None:
        """
        Set an inductance.
        """
        if val <= 0:
            raise ValueError("inductance must be positive.")
        self._value = val

    def get_impedance(self, omega: float = 0) -> complex:
        """
        Returns the impedance of the inductor, Z = jwL.
        """
        return 1j * omega * self.L

class VoltageSource(ActiveComponent):
    def __init__(self, name: str, nodeA: int, nodeB: int, voltage: float, phase: float = 0.0):
        super().__init__(name, nodeA, nodeB, value=voltage, phase=phase)

    def get_voltage(self) -> float:
        return self._value

class CurrentSource(ActiveComponent):
    def __init__(self, name: str, nodeA: int, nodeB: int, current: float, phase: float = 0.0):
        super().__init__(name, nodeA, nodeB, value=current, phase=phase)

    def get_current(self) -> float:
        return self._value

# Tolerance for checking impedance values if they are small, which will inflate
# current values
SHORT_TOL = 1e-12

def solve_nodal(components: list[Component], omega: float = 0.0) -> tuple[list[complex], dict[str, complex]]:

    all_nodes = {n for c in components for n in c.get_nodes()}
    # Checking if there is a reference node present
    if 0 not in all_nodes:
        raise ValueError("circuit has no reference node (node 0)")

    # Containing all nodes except the ground (0)
    nodal_list = sorted(all_nodes - {0})

    if not nodal_list:
        raise ValueError("circuit has no non-ground nodes")

    # Containing all voltage sources and short-circuit passive components
    branch_list = []

    for comp in components:
        if isinstance(comp, VoltageSource):
            branch_list.append(comp)
        elif isinstance(comp, PassiveComponent) and abs(comp.get_impedance(omega)) < SHORT_TOL:
            branch_list.append(comp)

    # Keyed by id() so the solver does not require Component to be hashable
    dt_nodes = {node: i for i, node in enumerate(nodal_list)}
    dt_branch = {id(c): i + len(nodal_list) for i, c in enumerate(branch_list)}
    size = len(nodal_list) + len(branch_list)

    # Coefficients for each of V1, V2, ..., IVS1, IVS2, ...
    # Matrix rows go in the order N1, N2, N3, ..., VS1, VS2...
    coefficients = np.zeros((size, size), dtype=complex)

    # Value after KCL or voltage drop across two nodes
    result = np.zeros(size, dtype=complex)

    for comp in components:
        # Retrieving index of node to modify values in matrix
        nodeA, nodeB = comp.get_nodes()
        A = None if nodeA == 0 else dt_nodes[nodeA]
        B = None if nodeB == 0 else dt_nodes[nodeB]
        # index of component in dt_branch
        b_index = dt_branch.get(id(comp))

        if b_index is not None:
            e = comp.get_phasor() if isinstance(comp, ActiveComponent) else 0j
            result[b_index] += e

            #If both nodes are not zero, then V_A - V_B = V
            if A is not None:
                coefficients[b_index][A] = 1 # +V_A
                coefficients[A][b_index] = 1 # Current entering node A

            if nodeB != 0:
                coefficients[b_index][B] = -1 #-V_B
                coefficients[B][b_index] = -1 # Current leaving node B

        elif isinstance(comp, PassiveComponent):
            # Using conductance/admittance
            Y = comp.admittance(omega)
            # Case where two nodes are not the ground
            if nodeA != 0 and nodeB != 0:
                # Current leaving node is positive
                coefficients[A][A] += Y
                coefficients[B][B] += Y
                coefficients[A][B] -= Y
                coefficients[B][A] -= Y
            # When one of the nodes is the ground, only one value is added to
            # the matrix
            if nodeA != 0 and nodeB == 0:
                coefficients[A][A] += Y
            if nodeB != 0 and nodeA == 0:
                coefficients[B][B] += Y
        
        elif isinstance(comp, CurrentSource):
            I = comp.get_current()

            # Ensure the current value is defined
            if I is None:
                raise ValueError(f"current source {comp.get_name()} has no value")

            # Modifying the result to account for KCL
            if A is not None:
                result[A] += -float(I)
            if B is not None:
                result[B] += float(I)
        else:
            raise TypeError(f"unsupported component: {type(comp).__name__}")
 
    #Solving for nodal voltages by using inverse matrix
    try:
        x = np.linalg.solve(coefficients, result)
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            "singular matrix"
        ) from exc

    # List of all the nodal voltages: V0, V1, V2, ...
    # Sized from the highest node number, not len(nodal_list), so v_nodes[n]
    # is always node n even when the netlist skips numbers.
    # Unused node numbers stay NaN so they can't be mistaken for 0 V.
    v_nodes = [complex("nan+nanj")] * (max(nodal_list) + 1)
    v_nodes[0] = 0j
    for i, node in enumerate(nodal_list):
        v_nodes[node] = complex(x[i])
 
    i_branches = {c.get_name(): complex(x[dt_branch[id(c)]]) for c in branch_list}
 
    return v_nodes, i_branches

def solve_dc(components: list[Component]) -> tuple[list[float], dict[str, float]]:
    """
    Solves the circuit values for DC, returning real values. Modifying solve_nodal
    to only take real components.
    """
    v_nodes, i_branches = solve_nodal(components, omega=0.0)
    return ([v.real for v in v_nodes],
            {name: i.real for name, i in i_branches.items()})

def format_json(component_list: list[Component]) -> str:
    comp_dict = dict()
    for component in component_list:
        A, B = component.get_nodes()
        comp_dict[component.get_name()] = {"Type": type(component).__name__,"Nodes": (A,B), "Value": component.get_value()}

    return json.dumps(comp_dict, indent=4)

if __name__ == "__main__":

    R1 = Resistor('R1', 1, 2, 890)
    R2 = Resistor('R2', 2, 0, 3300)
    R3 = Resistor('R3', 2, 3, 1100)
    R4 = Resistor('R4', 3, 0, 5300)
    VS1 = VoltageSource('VS1', 1, 0, 12)
    CS1 = CurrentSource('CS1', 3, 1, 0.008)

    components = [R1, R2, R3, VS1, CS1, R4]

    print(format_json(components))

    v_nodes, i_sources = solve_nodal(components)


# Update the passive circuit diagram so the box size is constant
# Add units to identify what each component is in the diagram
   
   



    