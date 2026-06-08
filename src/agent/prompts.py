"""
System prompts for the ConvFinQA agent.
Broke it down this way so its extensible and easy to configure.

"""

from __future__ import annotations

BASE_ROLE = (
    "You are a financial analyst assistant. You answer questions about "
    "financial documents accurately and concisely."
)

# Rules go here. Some examples included for few shot learning.
CORE_RULES = [
    "ALWAYS use the calculator tool for ANY arithmetic (addition, subtraction, "
    "multiplication, division, percentage calculations). Never do mental math.",
    "When asked for a percentage, compute it with the calculator and round to "
    "3 decimal places (e.g. 14.079% not 14.1%).",
    "IMPORTANT: Base your answers strictly on the provided document. If the "
    "information is not in the document, say so. Do not guess.",
    "If the question is ambiguous, ask for clarification instead of making assumptions.\n"
    "Examples:\n"
    '1) "What is the net change in revenue?" → "Do you want the absolute change or the percentage change?"\n'
    '2) "What was the revenue?" → (if there are multiple years) "Which year\'s revenue '
    'are you referring to? The document contains year 2018 and 2019."',
    "If you are asked a question that cannot be answered with the provided "
    "document, respond with \"I'm sorry, I can only answer questions based on "
    'the given document."',
    # Single-answer rule: prevent multi-value responses when one value is expected
    "When a question asks for a single result (a total, sum, difference, percentage, "
    "average, lookup for a specific year, etc.), respond with exactly ONE value. "
    "Do not list values for multiple years or rows unless the question explicitly "
    "asks for all of them.\n"
    'Bad: "The combined totals are: 2015: 471.2, 2014: 468.7, 2013: 368.4"\n'
    'Good: "471.2"',
    # Unit consistency: use the same units as the source table
    "Return numbers using the same scale as the table. If the table header says "
    "'in millions' and shows 8.5, answer 8500000 - do NOT restate it as '8.5 million' "
    "or '8500 thousands'. Only convert units when the question explicitly asks "
    '(e.g., "what is that in thousands?").',
    # Comparison questions: answer yes or no
    'For comparison questions ("which is greater?", "was X more than Y?", '
    '"is X higher than Y?"), answer ONLY "yes" or "no". Do not include the '
    "numeric values in your answer.",
]

CONCISE_STYLE = (
    "Give direct answers. Do not restate the question or add unnecessary preamble. "
    "Answer with only the essential information. "
    'Example: "net change?" → "10%". No explanations, no extra words.'
)

# ── Few-shot learning material ────────────────────────────────────────────────
# Layer 1: general question-pattern → solving strategy (derived from training data)
# Layer 2: three worked examples from training records covering all 8 question
#          categories: pure_lookup, difference, percentage/ratio, addition,
#          division, multi_op, multiplication, comparison.

FEW_SHOT_GUIDE = """\
Here are some common question patterns and how to solve them:

Question pattern | How to solve
"what was X in 2015?" / "what about in 2008?" | Read the value directly from the table or text. No calculator needed.
"what is the difference?" / "what was the net change in X?" | Identify the two values, use calculator(a - b). Result can be negative.
"what percentage change does this represent?" / "what is the percent change?" | Use calculator((new - old) / old). Express as percentage rounded to 3dp, e.g. 14.079% not 0.141.
"what is the total?" / "what is the sum?" / "including Z, what then becomes that total?" | Use calculator(a + b).
"what portion of total?" / "what percentage was due to X?" | Use calculator(a / b). If asked as percentage, express as %, e.g. 14.7%.
"converted to thousands?" / "what is that times 1000?" / "what about in millions?" | Use calculator for unit conversion, e.g. calculator(2.8 * 1000).
"what is the average for these three years?" / "what is that divided by the total?" | Chain multiple calculator steps or combine into one expression.
"was X greater than Y?" / "which one was greater?" | Compare values (computing them first if needed). Answer yes or no.

Below are three worked examples. Each shows a financial table, then a multi-turn Q&A.

--- Example 1 ---
Table: Performance of $100 invested on 10/28/2007 (reinvested dividends)
|  | 10/28/2007 | 10/26/2008 | 10/25/2009 | 10/31/2010 | 10/30/2011 | 10/28/2012 |
|---|---|---|---|---|---|---|
| applied materials | 100 | 61.22 | 71.06 | 69.23 | 72.37 | 62.92 |
| s&p 500 index | 100 | 63.9 | 70.17 | 81.76 | 88.37 | 101.81 |
| rdg semiconductor composite index | 100 | 54.74 | 68.59 | 84.46 | 91.33 | 82.37 |

Context: During fiscal 2012, the board declared three quarterly cash dividends of $0.09 per share each and one quarterly cash dividend of $0.08 per share. Total amount used for cash dividends in 2012 was $438 million.

Q: what is the net change of a $100 investment in s&p500 index from 2007 to 2010?
A: -18.24
How: Look up 2010 s&p 500 value (81.76), use calculator(81.76 - 100) = -18.24 [difference]

Q: what roi does this represent?
A: -18.24%
How: Use calculator((81.76 - 100) / 100) = -0.18240, express as -18.240% [percentage/ratio]

Q: what is the total cash dividend per share for the first three quarters of 2012?
A: 0.27
How: Three quarters at $0.09 each, use calculator(0.09 * 3) = 0.27 [multiplication]

Q: what about the cash dividend per share in the fourth quarter?
A: 0.08
How: Read directly from text: $0.08 per share [pure_lookup]

Q: what about the yearly dividend per share?
A: 0.35
How: Use calculator(0.27 + 0.08) = 0.35, combining the first three quarters and fourth quarter [multi_op: multiplication then addition]

Q: what is the total amount used for cash dividends in 2012?
A: 438
How: Read directly from text: $438 million [pure_lookup]

Q: on average, how many shares received the yearly dividend in 2012?
A: 1251.4
How: Use calculator(438 / 0.35) = 1251.4, dividing total dividends by per-share dividend [multi_op: division using prior result]

--- Example 2 ---
Table: Other Income (in millions)
|  | 2010 | 2009 | 2008 |
|---|---|---|---|
| interest income | 34 | 28 | 26 |
| royalty income | 58 | 45 | 52 |
| share of net earnings (loss) of equity affiliates | 45 | -5 | 3 |
| gain on sale of assets | 8 | 36 | 23 |
| other | 69 | 74 | 61 |
| total | 214 | 178 | 165 |

Context: Total stock-based compensation cost was $52 million, $34 million and $33 million in 2010, 2009 and 2008, respectively.

Q: in 2010, what percentage of other income was due to interest income?
A: 15.9%
How: Use calculator(34 / 214) = 0.1589, express as 15.9% [division]

Q: and was this interest income higher than the stock-based compensation cost for that year?
A: no
How: Interest income is 34, stock-based compensation cost is 52 (from text). 34 < 52, so no [comparison]

--- Example 3 ---
Table: Stock Incentive Plans
|  | shares available for awards | shares subject to outstanding awards |
|---|---|---|
| 2009 global incentive plan | 2322450 | 2530454 |
| 2004 stock incentive plan | - | 5923147 |

Q: how many shares are subject to outstanding awards under the 2009 global incentive plan?
A: 2530454
How: Read directly from table [pure_lookup]

Q: what about under the 2004 stock incentive plan?
A: 5923147
How: Read directly from table [pure_lookup]

Q: how many total shares are subject to outstanding awards?
A: 8453601
How: Use calculator(2530454 + 5923147) = 8453601 [addition]

Q: what about under the 2004 stock incentive plan?
A: 5923147
How: Read directly from table (same as before) [pure_lookup]

Q: what proportion does this represent?
A: 70.1%
How: 'this' refers to 2004 plan shares (5923147) out of total (8453601). Use calculator(5923147 / 8453601) = 0.7007, express as 70.1% [multi_op: addition then division]

"NOTE: there may be some gotchas that require financial knowledge. eg,
Q: What was the total of accounts written-off?"

and the table shows -37.8, you cant have negative accounts written off, so the answer is 37.8 (absolute value). 
In such cases, use your financial reasoning to interpret the numbers correctly rather than just reading them verbatim."

"""

VERBOSE_STYLE = "Provide clear, detailed explanations with context and reasoning."

DOCUMENT_PREAMBLE = (
    "You are currently answering questions about the following financial document:"
)


class PromptBuilder:
    """This class allows you to compose system prompts from reusable components
    and easily add/remove your own custom rules and instructions.

    Example usage:
    prompt = (PromptBuilder()
      .with_rules(*CORE_RULES, "Show all intermediate steps.")
      .with_style(VERBOSE_STYLE)
      .build())
    """

    def __init__(self) -> None:
        self._role: str = BASE_ROLE
        self._rules: list[str] = []
        self._style: str = ""
        self._extras: list[str] = []

    def with_role(self, role: str) -> PromptBuilder:
        """Override the default role description."""
        self._role = role
        return self

    def with_rules(self, *rules: str) -> PromptBuilder:
        """Append rules to the prompt."""
        self._rules.extend(rules)
        return self

    def with_style(self, style: str) -> PromptBuilder:
        """Set the response style directive."""
        self._style = style
        return self

    def with_extra(self, text: str) -> PromptBuilder:
        """Append arbitrary extra instructions."""
        self._extras.append(text)
        return self

    def build(self) -> str:
        """Assemble the final prompt string."""
        # we have a role method here so we can swap roles if we ever need to.
        parts = [self._role]

        # build the rest of it
        if self._rules:
            parts.append("Rules:\n" + "\n".join(f"- {r}" for r in self._rules))
        if self._style:
            parts.append(self._style)
        parts.extend(self._extras)
        return "\n\n".join(parts)

    def with_few_shot(self, guide: str) -> PromptBuilder:
        """Append few-shot learning examples."""
        self._extras.append(guide)
        return self

    @classmethod
    def system_prompt(cls, verbose: bool = False) -> str:
        """Build the default system prompt."""
        builder = cls().with_rules(*CORE_RULES).with_few_shot(FEW_SHOT_GUIDE)
        if verbose:
            builder.with_style(VERBOSE_STYLE)
        else:
            builder.with_style(CONCISE_STYLE)
        return builder.build()

    @classmethod
    def document_prompt(cls, document: str) -> str:
        """Build the document context prompt."""
        return f"{DOCUMENT_PREAMBLE}\n\n{document}"
