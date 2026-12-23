use crate::{
    AddVisitor, AnalysisFilter, FromServices, GroupCategory, QueryMatcher, Rule, RuleCategory,
    RuleExecutionContext, RuleGroup, RuleKey, RuleMetadata, ServiceBag, SignalEntry, SignalRuleKey,
    Visitor,
    context::{RuleContext, RuleInputs},
    diagnostics::AnalyzerPanicDiagnostic,
    matcher::{GroupKey, MatchQueryParams, Query},
    query::{QueryKey, Queryable},
    signals::{DiagnosticSignal, RuleSignal},
};
use biome_diagnostics::{Error, panic::catch_unwind};
use biome_rowan::{AstNode, Language, RawSyntaxKind, SyntaxKind, SyntaxKindSet, SyntaxNode};
use rustc_hash::{FxHashMap, FxHashSet};
use std::{
    any::TypeId,
    borrow,
    collections::{BTreeMap, BTreeSet},
    panic::AssertUnwindSafe,
};

/// Defines all the phases that the [RuleRegistry] supports.
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Phases {
    Syntax = 0,
    Semantic = 1,
}

/// Defines which phase a rule will run. This will be defined
/// by the set of services a rule demands.
pub trait Phase {
    fn phase() -> Phases;
}

/// If a rule do not need any service it can run on the syntax phase.
impl Phase for () {
    fn phase() -> Phases {
        Phases::Syntax
    }
}

pub trait RegistryVisitor<L: Language> {
    /// Record the category `C` to this visitor
    fn record_category<C: GroupCategory<Language = L>>(&mut self) {
        C::record_groups(self);
    }

    /// Record the group `G` to this visitor
    fn record_group<G: RuleGroup<Language = L>>(&mut self) {
        G::record_rules(self);
    }

    /// Record the rule `R` to this visitor
    fn record_rule<R>(&mut self)
    where
        R: Rule<Query: Queryable<Language = L, Output: Clone>> + 'static;
}

/// Stores metadata information for all the rules in the registry, sorted
/// alphabetically
#[derive(Debug, Default)]
pub struct MetadataRegistry {
    inner: BTreeSet<MetadataKey>,
}

impl MetadataRegistry {
    /// Adds the rule names registered in `other`.
    pub fn extend(&mut self, other: &Self) {
        self.inner.extend(other.inner.iter().copied());
    }

    /// Return a unique identifier for a rule group if it's known by this registry
    pub fn find_group(&self, group: &str) -> Option<GroupKey> {
        let key = self.inner.get(group)?;
        Some(key.into_group_key())
    }

    /// Return a unique identifier for a rule if it's known by this registry
    pub fn find_rule(&self, group: &str, rule: &str) -> Option<RuleKey> {
        let key = self.inner.get(&(group, rule))?;
        Some(key.into_rule_key())
    }

    pub(crate) fn insert_rule(&mut self, group: &'static str, rule: &'static str) {
        self.inner.insert(MetadataKey {
            inner: (group, rule),
        });
    }
}

impl<L: Language> RegistryVisitor<L> for MetadataRegistry {
    fn record_rule<R>(&mut self)
    where
        R: Rule<Query: Queryable<Language = L, Output: Clone>> + 'static,
    {
        self.insert_rule(<R::Group as RuleGroup>::NAME, R::METADATA.name);
    }
}

/// The rule registry holds type-erased instances of all active analysis rules
/// for each phase.
/// What defines a phase is the set of services that a phase offers. Currently
/// we have:
/// - Syntax Phase: No services are offered, thus its rules can be run immediately;
/// - Semantic Phase: Offers the semantic model, thus these rules can only run
///   after the "SemanticModel" is ready, which demands a whole transverse of the parsed tree.
pub struct RuleRegistry<L: Language> {
    /// Holds a collection of rules for each phase.
    phase_rules: [PhaseRules<L>; 2],
    panicked: bool,
}

impl<L: Language + Default> RuleRegistry<L> {
    pub fn builder<'a>(
        filter: &'a AnalysisFilter<'a>,
        root: &'a L::Root,
    ) -> RuleRegistryBuilder<'a, L> {
        RuleRegistryBuilder {
            filter,
            root,
            registry: Self {
                phase_rules: Default::default(),
                panicked: false,
            },
            execution_context: RuleExecutionContext::default(),
            visitors: BTreeMap::default(),
            services: ServiceBag::default(),
            diagnostics: Vec::new(),
        }
    }
}

/// Rules for one phase, indexed by the queries they accept. Both indexes
/// store positions in `rules` in registration order.
#[derive(Default)]
struct PhaseRules<L: Language> {
    /// Rules that match the concrete [TypeId] of the visitor's output.
    type_rules: FxHashMap<TypeId, Vec<usize>>,
    /// Each raw syntax kind indexes the rules that match nodes of that kind.
    /// Kinds with no rules have an empty list or lie beyond the end of the vector.
    syntax_rules: Vec<Vec<usize>>,
    /// Union of the kinds of all the [QueryKey::Syntax] rules in this phase
    syntax_kinds: SyntaxKindSet<L>,
    /// Each rule owns a single executor, even when it matches several kinds.
    rules: Vec<RegistryRule<L>>,
}

pub struct RuleRegistryBuilder<'a, L: Language> {
    filter: &'a AnalysisFilter<'a>,
    root: &'a L::Root,
    // Rule Registry
    registry: RuleRegistry<L>,
    /// The execution scopes of the rules to register. A rule whose scope is
    /// outside the context is skipped, as if the filter excluded it.
    execution_context: RuleExecutionContext,
    // Analyzer Visitors
    visitors: BTreeMap<(Phases, TypeId), Box<dyn Visitor<Language = L>>>,
    // Service Bag
    services: ServiceBag,
    diagnostics: Vec<Error>,
}

impl<L: Language + Default + 'static> RegistryVisitor<L> for RuleRegistryBuilder<'_, L> {
    fn record_category<C: GroupCategory<Language = L>>(&mut self) {
        if self.filter.match_category::<C>() {
            C::record_groups(self);
        }
    }

    fn record_group<G: RuleGroup<Language = L>>(&mut self) {
        if self.filter.match_group::<G>() {
            G::record_rules(self);
        }
    }

    /// Add the rule `R` to the list of rules stores in this registry instance
    fn record_rule<R>(&mut self)
    where
        R: Rule<Options: Default, Query: Queryable<Language = L, Output: Clone>> + 'static,
    {
        if !self.filter.match_rule::<R>() || !self.execution_context.includes(R::execution_scope())
        {
            return;
        }

        let phase = R::phase() as usize;
        let phase = &mut self.registry.phase_rules[phase];

        phase.insert_rule(<R::Query as Queryable>::key(), RegistryRule::new::<R>());

        <R::Query as Queryable>::build_visitor(&mut self.visitors, self.root);
    }
}

impl<L: Language + Default + 'static> PhaseRules<L> {
    /// Registers a rule under every syntax kind it matches or under its input type.
    ///
    /// A phase must use the same indexing scheme for all `SyntaxNode<L>`
    /// queries because [RuleRegistry::match_query] consults only one index
    /// per match.
    fn insert_rule(&mut self, key: QueryKey<L>, rule: RegistryRule<L>) {
        let rule_index = self.rules.len();
        match key {
            QueryKey::Syntax(key) => {
                assert!(!self.type_rules.contains_key(&TypeId::of::<SyntaxNode<L>>()));
                let rules = &mut self.syntax_rules;
                self.syntax_kinds = self.syntax_kinds.union(key);

                for kind in key.iter() {
                    let RawSyntaxKind(index) = kind.to_raw();
                    let index = usize::from(index);
                    if rules.len() <= index {
                        rules.resize_with(index + 1, Vec::new);
                    }
                    rules[index].push(rule_index);
                }
            }
            QueryKey::TypeId(key) => {
                assert!(self.syntax_rules.is_empty() || key != TypeId::of::<SyntaxNode<L>>());
                self.type_rules.entry(key).or_default().push(rule_index);
            }
        }

        self.rules.push(rule);
    }
}

impl<L: Language> AddVisitor<L> for BTreeMap<(Phases, TypeId), Box<dyn Visitor<Language = L>>> {
    fn add_visitor<F, V>(&mut self, phase: Phases, visitor: F)
    where
        F: FnOnce() -> V,
        V: Visitor<Language = L> + 'static,
    {
        self.entry((phase, TypeId::of::<V>()))
            .or_insert_with(move || Box::new((visitor)()));
    }
}

type BuilderResult<L> = (
    RuleRegistry<L>,
    ServiceBag,
    Vec<Error>,
    BTreeMap<(Phases, TypeId), Box<dyn Visitor<Language = L>>>,
);

impl<L: Language> RuleRegistryBuilder<'_, L> {
    pub fn with_execution_context(mut self, execution_context: RuleExecutionContext) -> Self {
        self.execution_context = execution_context;
        self
    }

    pub fn build(self) -> BuilderResult<L> {
        (
            self.registry,
            self.services,
            self.diagnostics,
            self.visitors,
        )
    }
}

impl<L: Language + 'static> QueryMatcher<L> for RuleRegistry<L> {
    fn match_query(&mut self, mut params: MatchQueryParams<L>) {
        if self.panicked {
            return;
        }

        let phase = &mut self.phase_rules[params.phase as usize];

        // A visitor can emit an owned syntax node through Query::new. Both
        // owned and borrowed nodes must reach the same rules for their kind.
        let rules = if !phase.syntax_rules.is_empty()
            && let Some(node) = params.query.downcast_ref::<SyntaxNode<L>>()
        {
            let kind = usize::from(node.kind().to_raw().0);
            let Some(entry) = phase.syntax_rules.get(kind) else {
                return;
            };
            entry
        } else {
            let key = match &params.query {
                Query::Syntax(_) => TypeId::of::<SyntaxNode<L>>(),
                Query::Other { data, .. } => data.as_ref().type_id(),
            };
            let Some(rules) = phase.type_rules.get(&key) else {
                return;
            };
            rules
        };

        // Custom queries can compute their range from mutable state. Syntax
        // nodes are immutable, so their panic location can wait until unwind.
        let query_range = match params.query {
            Query::Syntax(_) => None,
            Query::Other { .. } => Some(params.query.text_range()),
        };
        let mut panicked = false;

        // Run all the rules registered to this QueryMatch
        for &index in rules {
            let rule = &mut phase.rules[index];
            match catch_unwind(AssertUnwindSafe(|| (rule.run)(&mut params))) {
                Ok(result) => {
                    // TODO: #3394 track error in the signal queue
                    let _ = result;
                }
                Err(panic) => {
                    let query_range = query_range.unwrap_or_else(|| params.query.text_range());
                    let thread_name = std::thread::current().name().map(str::to_owned);
                    let diagnostic = AnalyzerPanicDiagnostic::new(
                        rule.key,
                        rule.category,
                        query_range,
                        panic,
                        thread_name,
                    );
                    params.signal_queue.push(SignalEntry {
                        signal: Box::new(DiagnosticSignal::new(move || diagnostic.clone())),
                        rule: SignalRuleKey::Internal,
                        instances: Default::default(),
                        text_range: query_range,
                        category: rule.category,
                    });
                    panicked = true;
                    break;
                }
            }
        }

        if panicked {
            self.panicked = true;
        }
    }

    fn syntax_query_kinds(&self, phase: Phases) -> Option<SyntaxKindSet<L>> {
        Some(self.phase_rules[phase as usize].syntax_kinds)
    }

    fn has_panicked(&self) -> bool {
        self.panicked
    }
}

pub(crate) type RuleLanguage<R> = QueryLanguage<<R as Rule>::Query>;
pub(crate) type QueryLanguage<N> = <N as Queryable>::Language;
pub(crate) type NodeLanguage<N> = <N as AstNode>::Language;

pub(crate) type RuleRoot<R> = LanguageRoot<RuleLanguage<R>>;
pub type LanguageRoot<L> = <L as Language>::Root;

/// Key struct for a rule in the metadata map, sorted alphabetically
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct MetadataKey {
    inner: (&'static str, &'static str),
}

impl MetadataKey {
    fn into_group_key(self) -> GroupKey {
        let (group, _) = self.inner;
        GroupKey::new(group)
    }

    fn into_rule_key(self) -> RuleKey {
        let (group, rule) = self.inner;
        RuleKey::new(group, rule)
    }
}

impl<'a> borrow::Borrow<(&'a str, &'a str)> for MetadataKey {
    fn borrow(&self) -> &(&'a str, &'a str) {
        &self.inner
    }
}

impl borrow::Borrow<str> for MetadataKey {
    fn borrow(&self) -> &str {
        self.inner.0
    }
}

/// Metadata entry for a rule and its group in the registry
pub struct RegistryRuleMetadata {
    pub group: &'static str,
    pub rule: RuleMetadata,
}

impl RegistryRuleMetadata {
    pub fn to_rule_key(&self) -> RuleKey {
        RuleKey::new(self.group, self.rule.name)
    }
}

/// All kinds matched by one rule share an executor and its suppression set.
struct RegistryRule<L: Language> {
    run: Box<RuleExecutor<L>>,
    key: RuleKey,
    category: RuleCategory,
}

/// Set of nodes this rule has suppressed from matching its query
#[derive(Default)]
pub struct RuleSuppressions<L: Language> {
    inner: FxHashSet<SyntaxNode<L>>,
}

impl<L: Language> RuleSuppressions<L> {
    /// Suppress query matching for the given node
    pub fn suppress_node(&mut self, node: SyntaxNode<L>) {
        self.inner.insert(node);
    }
}

/// Runs a concrete rule through the registry's common interface. The closure
/// keeps the rule's suppressed nodes across matches and reuses its typed
/// inputs when the rule's services allow sharing within a phase.
type RuleExecutor<L> = dyn FnMut(&mut MatchQueryParams<L>) -> Result<(), Error>;

impl<L: Language + Default + 'static> RegistryRule<L> {
    fn new<R>() -> Self
    where
        R: Rule<Options: Default, Query: Queryable<Language = L, Output: Clone>> + 'static,
    {
        let mut suppressions = RuleSuppressions::default();
        let mut inputs = None;
        let run: Box<RuleExecutor<L>> = Box::new(move |params| {
            if !suppressions.inner.is_empty()
                && let Some(node) = params.query.downcast_ref::<SyntaxNode<L>>()
                && suppressions.inner.contains(node)
            {
                return Ok(());
            }

            // SAFETY: The rule should never get executed in the first place
            // if the query doesn't match
            let query_result = params.query.downcast_ref().unwrap();
            let query_result = <R::Query as Queryable>::unwrap_match(params.services, query_result);
            // The analyzer consumes the registry in one run. Each executor
            // belongs to one phase, with fixed options and services. Resolve
            // them inside the panic boundary and retry failed lookups.
            let local;
            let bound = if <R::Query as Queryable>::Services::SHARED_WITHIN_PHASE {
                match &inputs {
                    Some(bound) => bound,
                    None => inputs.insert(RuleInputs::<R>::new(params.services, params.options)?),
                }
            } else {
                local = RuleInputs::<R>::new(params.services, params.options)?;
                &local
            };
            let ctx = RuleContext::from_inputs(
                &query_result,
                params.root,
                params.services,
                bound,
                params.options,
            );

            let rule_timer = crate::profiling::start_rule::<R>();
            let signals = R::run(&ctx);
            rule_timer.stop();

            for result in signals {
                let text_range =
                    R::text_range(&ctx, &result).unwrap_or_else(|| params.query.text_range());

                R::suppressed_nodes(&ctx, &result, &mut suppressions);

                let instances = R::instances_for_signal(&result);
                let signal = Box::new(RuleSignal::<R>::new(
                    params.root,
                    query_result.clone(),
                    result,
                    params.services,
                    params.suppression_action,
                    params.options,
                ));

                params.signal_queue.push(SignalEntry {
                    signal,
                    rule: RuleKey::rule::<R>().into(),
                    instances,
                    text_range,
                    category: <R::Group as RuleGroup>::Category::CATEGORY,
                });
            }

            Ok(())
        });

        Self {
            run,
            key: RuleKey::rule::<R>(),
            category: <R::Group as RuleGroup>::Category::CATEGORY,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        AnalysisFilter, AnalyzerOptions, ApplySuppression, Ast, GroupCategory, RuleExecutionScope,
        RuleMeta, SuppressionAction, context::RuleContext, matcher::Query,
    };
    use biome_diagnostics::{
        Diagnostic, DiagnosticExt, Error, category, print_diagnostic_to_string,
    };
    use biome_rowan::{
        AstNode, BatchMutation, SyntaxToken, TextRange,
        raw_language::{RawLanguage, RawLanguageKind, RawLanguageRoot, RawSyntaxTreeBuilder},
    };
    use std::collections::BinaryHeap;

    enum TestCategory {}

    impl GroupCategory for TestCategory {
        type Language = RawLanguage;
        const CATEGORY: RuleCategory = RuleCategory::Lint;

        fn record_groups<V: RegistryVisitor<Self::Language> + ?Sized>(_: &mut V) {}
    }

    enum TestGroup {}

    impl RuleGroup for TestGroup {
        type Language = RawLanguage;
        type Category = TestCategory;
        const NAME: &'static str = "test";

        fn record_rules<V: RegistryVisitor<Self::Language> + ?Sized>(_: &mut V) {}
    }

    enum PanicRule {}

    impl RuleMeta for PanicRule {
        type Group = TestGroup;
        const METADATA: RuleMetadata = RuleMetadata::new("next", "panicRule", "Test rule.", "raw");
    }

    impl Rule for PanicRule {
        type Query = Ast<RawLanguageRoot>;
        type State = ();
        type Signals = Option<Self::State>;
        type Options = ();

        fn run(_: &RuleContext<Self>) -> Self::Signals {
            panic!("intentional analyzer panic");
        }
    }

    macro_rules! declare_execution_rule {
        ($name:ident, $rule_name:literal $(, $scope:expr)?) => {
            enum $name {}

            impl RuleMeta for $name {
                type Group = TestGroup;
                const METADATA: RuleMetadata =
                    RuleMetadata::new("next", $rule_name, "Test rule.", "raw");
            }

            impl Rule for $name {
                type Query = Ast<RawLanguageRoot>;
                type State = ();
                type Signals = Option<Self::State>;
                type Options = ();

                $(
                    fn execution_scope() -> RuleExecutionScope {
                        $scope
                    }
                )?

                fn run(_: &RuleContext<Self>) -> Self::Signals {
                    None
                }
            }
        };
    }

    declare_execution_rule!(
        HostDocumentRule,
        "hostDocumentRule",
        RuleExecutionScope::HostDocument
    );
    // Keeps the default scope of `Rule::execution_scope`.
    declare_execution_rule!(SnippetRule, "snippetRule");

    struct TestSuppressionAction;

    impl SuppressionAction for TestSuppressionAction {
        type Language = RawLanguage;

        fn find_token_for_inline_suppression(
            &self,
            _: SyntaxToken<Self::Language>,
        ) -> Option<ApplySuppression<Self::Language>> {
            None
        }

        fn apply_inline_suppression(
            &self,
            _: &mut BatchMutation<Self::Language>,
            _: ApplySuppression<Self::Language>,
            _: &str,
            _: &str,
            _: &TextRange,
        ) {
        }

        fn apply_top_level_suppression(
            &self,
            _: &mut BatchMutation<Self::Language>,
            _: SyntaxToken<Self::Language>,
            _: &str,
        ) {
        }

        fn suppression_top_level_comment(&self, _: &str) -> String {
            String::new()
        }
    }

    #[test]
    fn filters_rules_by_execution_context() {
        assert_eq!(SnippetRule::execution_scope(), RuleExecutionScope::Snippet);

        fn registered_rule_count(context: RuleExecutionContext) -> usize {
            let root = RawLanguageRoot::unwrap_cast(RawSyntaxTreeBuilder::wrap_with_node(
                RawLanguageKind::ROOT,
                |builder| {
                    builder.token(RawLanguageKind::NUMBER_TOKEN, "1");
                },
            ));
            let filter = AnalysisFilter::default();
            let mut builder = RuleRegistry::builder(&filter, &root).with_execution_context(context);
            builder.record_rule::<HostDocumentRule>();
            builder.record_rule::<SnippetRule>();
            let (registry, _, diagnostics, _) = builder.build();
            assert!(diagnostics.is_empty());
            registry.phase_rules[Phases::Syntax as usize].rules.len()
        }

        assert_eq!(registered_rule_count(RuleExecutionContext::new()), 2);
        assert_eq!(
            registered_rule_count(RuleExecutionContext::new_host_document()),
            1
        );
        assert_eq!(
            registered_rule_count(RuleExecutionContext::from_scopes(
                RuleExecutionScope::Snippet
            )),
            1
        );
        assert_eq!(
            registered_rule_count(RuleExecutionContext::from_scopes(
                RuleExecutionScope::Snippet | RuleExecutionScope::HostDocument
            )),
            2
        );
    }

    #[test]
    fn rule_inputs_are_bound_once_per_analysis() {
        use crate::{AnalyzerConfiguration, AnalyzerRules, options::RuleOptions};
        use std::cell::RefCell;
        use std::sync::Arc;

        enum Capture {}

        impl RuleMeta for Capture {
            type Group = TestGroup;
            const METADATA: RuleMetadata =
                RuleMetadata::new("next", "capture", "Test rule.", "raw");
        }

        impl Rule for Capture {
            type Query = Ast<RawLanguageRoot>;
            type State = ();
            type Signals = Option<()>;
            type Options = Arc<usize>;

            fn run(ctx: &RuleContext<Self>) -> Self::Signals {
                ctx.get_service::<RefCell<Vec<usize>>>()
                    .unwrap()
                    .borrow_mut()
                    .push(**ctx.options());
                None
            }
        }

        let root = RawLanguageRoot::unwrap_cast(RawSyntaxTreeBuilder::wrap_with_node(
            RawLanguageKind::ROOT,
            |builder| {
                builder.token(RawLanguageKind::NUMBER_TOKEN, "1");
            },
        ));
        for value in [1usize, 2] {
            let input = Arc::new(value);
            let mut rules = AnalyzerRules::default();
            rules.push_rule(
                RuleKey::rule::<Capture>(),
                RuleOptions::new(input.clone(), None),
            );
            let options = AnalyzerOptions::default()
                .with_configuration(AnalyzerConfiguration::default().with_rules(rules));
            let filter = AnalysisFilter::default();
            let mut builder = RuleRegistry::builder(&filter, &root);
            builder.record_rule::<Capture>();
            let (mut registry, mut services, _, _) = builder.build();
            services.insert_service(RefCell::new(Vec::<usize>::new()));
            assert_eq!(Arc::strong_count(&input), 2);
            for _ in 0..2 {
                registry.match_query(MatchQueryParams {
                    phase: Phases::Syntax,
                    root: &root,
                    query: Query::Syntax(root.syntax()),
                    services: &services,
                    signal_queue: &mut BinaryHeap::new(),
                    suppression_action: &TestSuppressionAction,
                    options: &options,
                });
                assert_eq!(Arc::strong_count(&input), 3);
            }
            assert_eq!(
                *services
                    .get_service::<RefCell<Vec<usize>>>()
                    .unwrap()
                    .borrow(),
                [value, value]
            );
            drop(registry);
            assert_eq!(Arc::strong_count(&input), 2);
        }
    }

    #[test]
    fn reports_rule_panics_as_diagnostics() {
        check_panic(false);
        check_panic(true);
    }

    fn check_panic(borrowed: bool) {
        let root = RawLanguageRoot::unwrap_cast(RawSyntaxTreeBuilder::wrap_with_node(
            RawLanguageKind::ROOT,
            |builder| {
                builder.token(RawLanguageKind::NUMBER_TOKEN, "1");
            },
        ));
        let filter = AnalysisFilter::default();
        let mut builder = RuleRegistry::builder(&filter, &root);
        builder.record_rule::<PanicRule>();
        let (mut registry, services, diagnostics, _) = builder.build();
        assert!(diagnostics.is_empty());

        let options = AnalyzerOptions::default();
        let suppression_action = TestSuppressionAction;
        let mut signal_queue = BinaryHeap::new();
        registry.match_query(MatchQueryParams {
            phase: Phases::Syntax,
            root: &root,
            query: if borrowed {
                Query::Syntax(root.syntax())
            } else {
                Query::new(root.syntax().clone())
            },
            services: &services,
            signal_queue: &mut signal_queue,
            suppression_action: &suppression_action,
            options: &options,
        });

        assert!(registry.has_panicked());
        let entry = signal_queue.pop().expect("panic diagnostic");
        assert!(matches!(entry.rule, SignalRuleKey::Internal));

        let diagnostic = entry.signal.diagnostic().expect("panic diagnostic");
        assert_eq!(
            diagnostic.category(),
            Some(category!("internalError/panic"))
        );
        assert_eq!(
            diagnostic.get_span(),
            Some(root.syntax().text_trimmed_range())
        );
        let diagnostic = Error::from(diagnostic)
            .with_file_path("example.raw")
            .with_file_source_code("1");
        let output = print_diagnostic_to_string(&diagnostic);
        assert!(output.contains("test/panicRule"), "{output}");
        assert!(output.contains("intentional analyzer panic"), "{output}");

        registry.match_query(MatchQueryParams {
            phase: Phases::Syntax,
            root: &root,
            query: if borrowed {
                Query::Syntax(root.syntax())
            } else {
                Query::new(root.syntax().clone())
            },
            services: &services,
            signal_queue: &mut signal_queue,
            suppression_action: &suppression_action,
            options: &options,
        });
        assert!(signal_queue.is_empty());
    }
}
