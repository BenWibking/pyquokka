# PyQuokka

PyQuokka compiles semantic physics declarations into deterministic AMR
execution plans while keeping distributed mesh state in C++.

## Language

**Field**:
A mesh quantity whose semantic identity and storage schema are declared together.

**Semantic Type**:
A stable description of what a quantity means independently of its storage.

**Resource**:
A versioned use of a field or semantic type, such as current state, next state, or flux contribution.

**Task**:
A declared operation with explicit resource reads, creations, contributions, and spatial footprint.

**Execution Plan**:
The authoritative ordered form containing resolved storage, invocations, and AMR lifecycle operations.

## Relationships

- A **Field** has exactly one **Semantic Type** identity.
- A **Field** supplies current, next, and flux **Resources**.
- A **Task** reads, creates, or contributes **Resources**.
- The compiler lowers **Tasks** into one **Execution Plan**.

## Example dialogue

> **Developer:** "Does the advection operator separately register the scalar's storage and meaning?"
> **Domain expert:** "No. It declares one **Field**, then its **Task** reads the current **Resource**, creates the next one, and contributes flux."

## Flagged ambiguities

- "field" previously meant only a storage schema; it now means the combined semantic and storage declaration.
