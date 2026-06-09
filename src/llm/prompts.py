"""
Prompt templates for all LLM interactions across the three pipeline stages.

All prompts are centralized here for easy maintenance and version control.
"""

# =============================================================================
# Stage 1: Sensitive Function Extraction
# =============================================================================

STAGE1_EXTRACT_FUNCTIONS = """
You are an expert in secure coding and C/C++ API development. Analyze the following document snippet to:
1. Identify potentially vulnerable functions
2. Determine their role in taint analysis (Source, Sink, or Inter_procedural_API)

**Definitions**:
- Source: Functions that introduce untrusted data into the program (e.g., reading user input, network data)
- Sink: Functions that consume data in a security-sensitive way (e.g., system commands, file operations)
- Inter_procedural_API: Functions that process data between sources and sinks

**Required Output Format**:
Return a SINGLE JSON array containing ALL vulnerable functions found, using this exact format:
{{
    "functions": [
        {{
            "function_name": "LibRaw::dcraw_clear_mem",
            "taint_role": "Source",
            "reason": "Reads untrusted image data"
        }},
        {{
            "function_name": "bad_pixels",
            "taint_role": "Inter_procedural_API",
            "reason": "Processes image data between input and output"
        }}
    ]
}}
If no vulnerable functions are found, return: {{"functions": []}}

**Document Content**:
{content}
"""

# =============================================================================
# Stage 2: Taint Specification Generation
# =============================================================================

STAGE2_TAINT_SPEC = """
Below is a function from the {project} project along with its file location:
File path: {file}
Function name: {func}

Based on your knowledge and understanding of {project}, determine which of the following model types best describe this function (may be multiple), and fill in the data-flow parameter parts:

1. **sourceModel**
   Represents a function that is a data source (reads from external input, files, network, user input).
   Data-flow parameter refers to the function's input parameter, e.g. Argument[*0], Argument[*1], or ReturnValue.
   Output format: - ["", "", false, "{func}", "", "", "data-flow-param", "local", "manual"]

2. **sinkModel**
   Represents a function that is a data sink or performs sensitive operations (writes to file, network send, calls dangerous APIs).
   Data-flow parameter refers to the function's sensitive input/output parameter, e.g. Argument[*0], Argument[*1], or ReturnValue.
   Output format: - ["", "", false, "{func}", "", "", "data-flow-param", "remote-sink", "manual"]

3. **summaryModel**
   Represents a function that propagates data between input parameters and return value (data-flow through).
   Data-flow parameters:
   - 4th from end: input parameter, e.g. Argument[*0], Argument[*1]
   - 3rd from end: output or return value, e.g. Argument[*0], Argument[*1], or ReturnValue
   Output format: - ["", "", false, "{func}", "", "", "input-param", "return-value", "taint", "manual"]

Important notes:
- If a function fits multiple model types, output each result on its own line.
- Output ONLY the YAML data lines (starting with "- ["), no explanations.
- Separate namespace from function name. For example, "Magick::Image::gaussianBlurChannel" should have "Magick::Image" as namespace in the first position, and "gaussianBlurChannel" as the function name.
- Do NOT include function parameters like "( const ChannelType channel_, ...)" in the function name.
- Correct example: ["MagickWand", "", false, "MagickGetImageBluePrimary", "", "", "Argument[*0]", "local", "manual"]
"""

# =============================================================================
# Stage 2: Function Name Only Extraction
# =============================================================================

STAGE2_EXTRACT_FUNC_NAMES = """
You are an expert in secure coding and C/C++ API development. Analyze the following document snippet to see if it contains function names that could lead to vulnerabilities.

**Required Output Format**:
Return a SINGLE JSON array containing ALL vulnerable functions found, using this exact format:
{{
    "functions": [
        {{"function_name": "LibRaw::dcraw_clear_mem"}},
        {{"function_name": "bad_pixels"}}
    ]
}}
If no vulnerable functions are found, return: {{"functions": []}}

**Document Content**:
{content}
"""

# =============================================================================
# Knowledge Base: Document Semantic Extraction (Section 4.3.1)
# =============================================================================

KB_DOC_SEMANTIC_EXTRACT = """
You are a security analyst specializing in C/C++ library APIs. Analyze the following developer documentation snippet and extract the core security-relevant functional intent.

Focus on:
1. Whether the function performs permission checks or access control operations
2. Whether it involves data encryption, decryption, or cryptographic key management
3. Whether it interacts with system resources, kernel interfaces, or external devices
4. Whether it processes untrusted input data from external environments
5. The overall security purpose and potential risks associated with this function

Output a concise, structured semantic description (3-5 sentences) that captures the function's security-relevant behavior in abstract terms. Do NOT include specific variable names, file paths, or implementation details — focus on the functional intent.

**Document Content**:
{doc_text}
"""

# =============================================================================
# Knowledge Base: Code Behavior Semantic Extraction (Section 4.3.1)
# =============================================================================

KB_CODE_SEMANTIC_EXTRACT = """
You are a security-focused code analyst. Analyze the following C/C++ function definition body and extract its core security-relevant behavioral features.

Focus on:
1. Whether the function calls known security-sensitive or dangerous APIs (e.g., system(), exec(), memcpy(), strcpy(), malloc(), free(), etc.)
2. Whether it contains conditional checks, state validations, or error handling logic that could affect security
3. Whether it accesses or modifies critical variables, shared resources, or global state
4. Whether it performs explicit or implicit data flow operations (reading input, writing output, transforming data between sources and sinks)
5. Whether it handles memory allocation/deallocation, file I/O, network communication, or process management

Output a concise, structured behavioral description (4-6 sentences) that captures the function's key security-relevant behavior. Abstract away concrete variable names, specific function names, and implementation details — describe the behavioral patterns in generic, reusable terms.

**Function Code**:
{code_body}
"""

# =============================================================================
# Knowledge Base: Semantic Abstraction (Section 4.3.1 — Abstraction Step)
# =============================================================================

KB_SEMANTIC_ABSTRACTION = """
You are a code semantics abstraction engine. Given a raw semantic analysis of a sensitive function, your task is to transform it into a generic, project-independent representation.

## Abstraction Rules

Replace all concrete implementation details with generic behavioral patterns:

1. **Variable names → Generic semantic roles**:
   - "buf", "buffer" → "data buffer"
   - "key", "secret" → "cryptographic key material"
   - "ctx", "context" → "operation context"
   - "fd", "sock" → "file/socket descriptor"
   - "ptr", "data" → "memory pointer / data reference"
   - Struct field names → their semantic purpose (e.g., "conn->port" → "network port configuration")

2. **Concrete function names → Behavioral patterns**:
   - "malloc/calloc/realloc" → "dynamic memory allocation"
   - "memcpy/strcpy/sprintf" → "memory/data copy operation"
   - "fopen/fread/fwrite" → "file I/O operation"
   - "socket/bind/listen/accept/connect" → "network socket operation"
   - "system/popen/exec" → "external command execution"
   - "EVP_*/RSA_*/AES_*" → "cryptographic operation"
   - "pthread_mutex_lock" → "acquiring synchronization lock for shared resource protection"
   - Specific validation/check functions → "input validation / boundary check"

3. **Local helper functions → Abstracted roles**:
   - Internal cleanup/teardown → "resource cleanup and deallocation"
   - Internal init/setup → "resource initialization and configuration"
   - Internal conversion/transform → "data format conversion / transformation"

4. **Concrete error values → Error handling patterns**:
   - "return -1 / NULL" → "error signaling via return value"
   - "goto error / cleanup" → "structured error handling with resource cleanup"

## Input: Raw Semantic Analysis

{raw_semantics}

## Required Output

Transform the above analysis into a fully abstracted semantic representation (4-6 sentences). The result should describe the function's security-relevant behavior using ONLY generic, project-independent language that can apply across different codebases and coding styles. Do NOT mention any specific variable names, function names, or implementation details.

Output only the abstracted semantic text, no other formatting.
"""

# =============================================================================
# Retrieval Query: Function Summary Generation (Section 4.3.2)
# =============================================================================

QUERY_SUMMARY_GENERATE = """
You are a code analysis assistant. Given the following C/C++ function definition, generate a brief functional summary that describes what this function does at a high level.

Requirements:
- Focus on the core behavior and purpose, NOT implementation details
- Use 2-3 concise sentences
- Avoid specific variable names, type names, or line references
- Describe in natural language what operation(s) the function performs

**Function Name**: {function_name}
**Function Code**:
{function_code}

Output only the summary text, no additional formatting.
"""

# =============================================================================
# RAG-Based Sensitivity Judgment (Section 4.3.3)
# =============================================================================

RAG_SENSITIVITY_JUDGE = """
You are an expert security analyst specializing in identifying security-sensitive functions in C/C++ libraries. Your task is to determine whether a given function exhibits sensitive behavior that could introduce security vulnerabilities.

## Function to Analyze

**Function Name**: {function_name}
**Function Code**:
```c
{function_code}
```

## Retrieved Sensitive Function Knowledge

Below are the Top-3 most semantically similar known sensitive functions retrieved from the knowledge base. Use this information as reference context for your judgment:

{retrieved_knowledge}

## Analysis Instructions

1. **Identify Core Operations**: Analyze the function's definition body to identify its core operations — does it handle resource management, permission control, memory operations, external I/O, cryptographic operations, or data transformation?

2. **Semantic Alignment**: Compare the function's behavior with the retrieved sensitive function knowledge. Does this function exhibit behavioral patterns similar to known sensitive functions? Does it lack expected safety checks or protective logic that similar functions typically include?

3. **Sensitivity Determination**: Based on your analysis and the reference knowledge, determine:
   - Whether this function is security-sensitive
   - Which taint role best describes it: Source (introduces untrusted data), Sink (consumes data in a security-sensitive manner), or Inter_procedural_API (processes/transforms data between sources and sinks)
   - A confidence score (0.0 to 1.0) for your judgment
   - The primary reasoning behind your determination

## Required Output Format

Return a SINGLE JSON object:
{{
    "is_sensitive": true/false,
    "taint_role": "Source" | "Sink" | "Inter_procedural_API" | "None",
    "confidence_score": 0.0-1.0,
    "reasoning": "Detailed explanation of why this function is or is not sensitive..."
}}

Only return valid JSON — no other text.
"""
