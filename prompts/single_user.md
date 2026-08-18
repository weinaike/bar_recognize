Analyze the attached image and determine whether the galaxy contains a bar. Apply the Stage 2 bar identification criteria from your instructions.

First, describe the bar-relevant morphological features you currently observe in the image, in this order: the outer disk halo (extent, shape, orientation), the bulge (brightness, compactness, round vs. embedded in an elongated structure), any spiral arms, and the intermediate-brightness zone between bulge and disk (smooth regular ellipse vs. stretched along one direction and contracted along the perpendicular one; orientation of the stretch; contrast with the halo).

Then give the final result as a raw JSON object (no markdown code fences), placed after the description, in exactly this format:
{
  "contains_bar": true|false,
  "confidence": "high|medium|low",
  "bar_pa_deg": <position angle of the bar major axis in degrees within the image frame, measured counterclockwise from the up direction; null if no bar>,
  "reasoning": "<one short sentence citing the visual features observed>"
}
