# Tunable parameters (K1P knowledge)

Generic text: it describes a mechanism of the skill language and says nothing about the game.

## Tunable parameters
A skill may declare numeric parameters that an automatic procedure can tune afterwards. A parameter is three module-level literals, written before `def skill`:

```python
PARAM_LIMIT = 4        # the default value the code starts with
PARAM_LIMIT_MIN = 1    # the smallest value you consider reasonable
PARAM_LIMIT_MAX = 9    # the largest value you consider reasonable
```

Use `PARAM_LIMIT` in the code like any constant, for example in a comparison that decides whether the skill applies or how it chooses. The names are yours (`PARAM_<NAME>`); the three literals must be plain ints or floats with MIN < MAX and MIN <= default <= MAX. Declare at most 3 parameters, only for numbers whose best value you cannot be sure of. The procedure only rewrites the default literal and re-measures the skill on development states; it cannot change your logic. Declaring parameters is optional: a skill without them is evaluated exactly as written.

## Required parameter declaration
**Your skill MUST declare 1 to 3 tunable parameters.** A reply without a valid declaration is rejected and you are asked to answer again.

1. Before `def skill`, write three literals per parameter, one per line: `PARAM_<NAME>` (your default), `PARAM_<NAME>_MIN` and `PARAM_<NAME>_MAX`. They are plain ints or floats with MIN < MAX and MIN <= default <= MAX.
2. Use every parameter inside the code, in a comparison or a calculation that decides whether the skill returns an action or which action it returns. A parameter that is never used is rejected.
3. Parameterise the numbers you would otherwise write as a threshold, limit, margin or weight inside your own logic, and set the bounds to the range you find plausible. Do not parameterise action identifiers, list positions or other structural numbers.
4. Your default is your best guess. A deterministic search will later try values between MIN and MAX on development data and keep a better value if it finds one.

A complete valid reply looks like this (the logic only demonstrates the syntax and the format; write your own logic for the objective):

```json
{"name": "example_threshold_rule", "description": "returns the first allowed action unless many actions are allowed", "applicability": "states with few allowed actions",
 "source": "PARAM_LIMIT = 3\nPARAM_LIMIT_MIN = 1\nPARAM_LIMIT_MAX = 6\n\ndef skill(state):\n    options = [a for a in state.legal_actions if a != NOOP]\n    if len(options) > PARAM_LIMIT:\n        return None\n    return options[0] if options else None"}
```

