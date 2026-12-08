# Development Philosophy
- Simplicity: Write simple, straightforward code
- Readability: Make code easy to understand
- Performance: Consider performance without sacrificing readability
- Maintainability: Write code that's easy to update
- Reusability: Create reusable components and functions
- Less Code = Less Debt: Minimize code footprint

# Coding Best Practices
- Early Returns: Use to avoid nested conditions
- Descriptive Names: Use clear variable/function names
- DRY Code: Don't repeat yourself
- Code Style: Consider functional, immutable and stateless approaches while balancing verbosity and clarity
- Function Ordering: Define composing functions before their components
- TODO Comments: Mark issues in existing code with "TODO:" prefix
- Readability: Prioritize simplicity and readability over clever oneliners
- Build Iteratively: Prefer building in phases, add functionalities incrementally and verify it works before adding complexity
- Clean logic: Keep core logic clean and push implementation details to the edges
- File Organization: Balance file organization with simplicity - use an appropriate number of files for the project scale

# Code Style and Formatting
- MUST use meaningful, descriptive variable and function names
- NEVER use emoji, or unicode that emulates emoji (e.g. ✓, ✗).
- Use snake_case for functions/variables, PascalCase for classes, UPPER_CASE for constants
- Limit line length to 88 characters (borrowed from ruff formatter standard)

# Documentation
- MUST include docstrings for all public functions, classes, and methods
- MUST document function parameters, return values, and exceptions raised
- Keep comments up-to-date with code changes
- Include examples in docstrings for complex functions