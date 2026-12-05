# Taxonomy reconciliation — client `base` (fingerprint 211933f87f0a)

**131 values to decide** in `decisions.yaml`.


## Attribute values

| App field | VLM values | Match | To decide | App-only |
|---|---|---|---|---|
| colours | 47 | 47 | 0 | 0 |
| embellishments | 44 | 41 | 3 | 2 |
| finishing | 26 | 26 | 0 | 11 |
| material | 53 | 53 | 0 | 0 |
| mod_details[accessories] | 6 | 0 | 6 | 0 |
| mod_details[bags] | 34 | 28 | 6 | 16 |
| mod_details[luggage] | 4 | 0 | 4 | 13 |
| mod_details[ready-to-wear] | 89 | 78 | 11 | 1 |
| mod_details[shoes] | 30 | 29 | 1 | 7 |
| pattern | 25 | 25 | 0 | 0 |

## Categories and subcategories


## VLM attributes without an app field

Add `app: {field: <import field>}` or `app: {field: null}` to each:

- accessories.yaml: accessory_closure
- eyewear.yaml: frame_shape, lens_color, frame_material
- jewelry.yaml: jewelry_material, gemstone
- luggage.yaml: luggage_type
- ready_to_wear.yaml: fit, length, neckline, collar, sleeve_length, sleeve_type, waist, lining
- watches.yaml: dial_shape, strap_type, movement
