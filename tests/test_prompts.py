"""Tests for src/agent/prompts.py - PromptBuilder and prompt constants."""

from src.agent.prompts import (
    BASE_ROLE,
    CONCISE_STYLE,
    CORE_RULES,
    DOCUMENT_PREAMBLE,
    FEW_SHOT_GUIDE,
    VERBOSE_STYLE,
    PromptBuilder,
)


class TestPromptConstants:
    def test_base_role_not_empty(self):
        assert BASE_ROLE and isinstance(BASE_ROLE, str)

    def test_core_rules_is_list(self):
        assert isinstance(CORE_RULES, list)

    def test_core_rules_all_strings(self):
        for rule in CORE_RULES:
            assert isinstance(rule, str)
            assert len(rule) > 0

    def test_concise_style_not_empty(self):
        assert CONCISE_STYLE and isinstance(CONCISE_STYLE, str)

    def test_verbose_style_not_empty(self):
        assert VERBOSE_STYLE and isinstance(VERBOSE_STYLE, str)

    def test_document_preamble_not_empty(self):
        assert DOCUMENT_PREAMBLE and isinstance(DOCUMENT_PREAMBLE, str)


class TestPromptBuilder:
    def test_default_build_contains_role(self):
        prompt = PromptBuilder().build()
        assert BASE_ROLE in prompt

    def test_with_role_overrides_default(self):
        custom_role = "You are a tax accountant."
        prompt = PromptBuilder().with_role(custom_role).build()
        assert custom_role in prompt
        assert BASE_ROLE not in prompt

    def test_with_rules_adds_rules(self):
        prompt = PromptBuilder().with_rules("Rule A", "Rule B").build()
        assert "- Rule A" in prompt
        assert "- Rule B" in prompt
        assert "Rules:" in prompt

    def test_with_rules_multiple_calls_accumulate(self):
        prompt = PromptBuilder().with_rules("Rule 1").with_rules("Rule 2").build()
        assert "Rule 1" in prompt
        assert "Rule 2" in prompt

    def test_no_rules_section_when_empty(self):
        prompt = PromptBuilder().build()
        assert "Rules:" not in prompt

    def test_with_style(self):
        prompt = PromptBuilder().with_style("Be very detailed.").build()
        assert "Be very detailed." in prompt

    def test_with_extra(self):
        prompt = PromptBuilder().with_extra("Always cite sources.").build()
        assert "Always cite sources." in prompt

    def test_with_few_shot(self):
        guide = "Example Q&A here."
        prompt = PromptBuilder().with_few_shot(guide).build()
        assert guide in prompt

    def test_chaining_returns_self(self):
        builder = PromptBuilder()
        assert builder.with_role("x") is builder
        assert builder.with_rules("y") is builder
        assert builder.with_style("z") is builder
        assert builder.with_extra("w") is builder
        assert builder.with_few_shot("v") is builder

    def test_full_chain(self):
        prompt = (
            PromptBuilder()
            .with_role("Custom role")
            .with_rules("R1", "R2")
            .with_style("Concise")
            .with_extra("Extra instructions")
            .build()
        )
        assert "Custom role" in prompt
        assert "- R1" in prompt
        assert "- R2" in prompt
        assert "Concise" in prompt
        assert "Extra instructions" in prompt

    def test_parts_separated_by_double_newline(self):
        prompt = PromptBuilder().with_rules("Rule").with_style("Style").build()
        # Role, rules, and style should be separated by \n\n
        parts = prompt.split("\n\n")
        assert len(parts) >= 3


class TestPromptBuilderClassMethods:
    def test_system_prompt_concise(self):
        prompt = PromptBuilder.system_prompt(verbose=False)
        assert BASE_ROLE in prompt
        assert CONCISE_STYLE in prompt
        assert VERBOSE_STYLE not in prompt
        # All core rules should be present
        for rule in CORE_RULES:
            assert rule in prompt

    def test_system_prompt_includes_few_shot(self):
        prompt = PromptBuilder.system_prompt()
        assert FEW_SHOT_GUIDE in prompt
        assert "--- Example 1 ---" in prompt
        assert "--- Example 2 ---" in prompt
        assert "--- Example 3 ---" in prompt

    def test_system_prompt_verbose(self):
        prompt = PromptBuilder.system_prompt(verbose=True)
        assert BASE_ROLE in prompt
        assert VERBOSE_STYLE in prompt
        assert CONCISE_STYLE not in prompt

    def test_system_prompt_default_is_concise(self):
        prompt = PromptBuilder.system_prompt()
        assert CONCISE_STYLE in prompt

    def test_document_prompt_wraps_document(self):
        doc = "<document>Some financial data</document>"
        prompt = PromptBuilder.document_prompt(doc)
        assert DOCUMENT_PREAMBLE in prompt
        assert doc in prompt

    def test_document_prompt_format(self):
        doc = "test doc"
        prompt = PromptBuilder.document_prompt(doc)
        assert prompt == f"{DOCUMENT_PREAMBLE}\n\n{doc}"
