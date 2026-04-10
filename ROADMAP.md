# FineLine Development Roadmap

## Core Philosophy (Updated: Semantic Redrafting Paradigm)
1. **Cognitive Scene Deconstruction:** Use Visual Language Models to determine the global stylistic medium ("watercolor") and hierarchically segment subjects ("tree", "boy").
2. **Conditioned Logically-Driven Drawing:** Do NOT blindly mathematically trace edges. Draft new raster outlines for each isolated semantic subject based heavily on the original geometry *but fundamentally guided* by the AI's ontological understanding of what that object should look like in that specific medium.
3. **Layered Semantic Assembly:** Compile the individually generated semantic items into a master multi-layer layout.
4. **Final Topology:** Vectorize the pristine "intelligently assembled" raster linework.

---

## Phase 1: Cognitive Deconstruction Engine (Current)
- [ ] Connect a VLM / LMM to read the image and establish Medium (e.g. Watercolor, Pencil).
- [ ] Direct the VLM to return exact coordinates/bounding boxes for ontological objects.
- [ ] Pass coordinates to SAM 2 for tight semantic target isolation.

## Phase 2: Conditioned Raster Synthesis
- [ ] Build the loop: For every isolated object mask, crop the original image patch.
- [ ] Pass the Subject Patch + Global Medium context + "Object Name" to a conditioned generative model (e.g., ControlNet Lineart).
- [ ] Output a crisp, stylized raster tracing of just that specific object, drawn with the logic of its ontological class.

## Phase 3: Semantic Layer Compositing
- [ ] Create a master canvas.
- [ ] Drop the generated raster boundaries back into their exact native coordinate positions.
- [ ] Resolve overlaps/occlusions conceptually (e.g. boy is in front of the tree).

## Phase 4: Final Vectorization 
- [ ] Pass the final assembled raster master-image into the Vector Synthesis Engine.
- [ ] Collapse edges into pure centerline topology.
- [ ] Export to professional, layer-separated SVG.
