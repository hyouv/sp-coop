# Target-layout experiment

- Training remains paused until the user explicitly starts this new experiment.
- All rule queries and moves use the pinned original JavaScript Match engine. Do not implement a second rules simulator or write board/hand state in the executor.
- The network chooses the target formation. The deterministic executor only realizes it; it never optimizes combat strength, sells pieces, destroys summons, changes equipment, or silently substitutes a target.
- Operator identity is instance UID, not name or catalog ID. Preserve equipment attachment, elite state, and inventory.
- Summons depend on their owner's final position, facing, and loadout. Use original-engine legality and re-read actual summon instances after each move.
- Keep the previous project, weights and engine unchanged. New outputs belong here. Do not resume the old run with the changed action space.
