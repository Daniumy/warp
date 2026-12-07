use anyhow::{Result, bail};
use warp_cli::agent::{Harness, HarnessTransport};

use super::*;
use crate::ai::agent_sdk::driver::harness::{HarnessKind, harness_kind};

fn gateway(protocol: GatewayProtocol) -> ResolvedGateway {
    ResolvedGateway {
        version: 1,
        config_id: uuid::Uuid::new_v4(),
        model_id: uuid::Uuid::new_v4(),
        protocol,
        base_url: "https://gateway.example/v1/responses".into(),
        model: "deployment".into(),
        credential: GatewayCredential::ApiKey {
            api_key: "private-test-key".into(),
        },
    }
}

#[test]
fn acp_gateway_launch_keeps_credentials_out_of_resolved_environment() {
    use crate::ai::agent_sdk::driver::{AgentDriverOptions, split_run_options};

    for (harness, protocol) in [
        (Harness::Claude, GatewayProtocol::AnthropicMessages),
        (Harness::Codex, GatewayProtocol::OpenAiResponses),
    ] {
        let root = tempfile::tempdir().unwrap();
        let (_, config) = split_run_options(AgentDriverOptions {
            working_dir: root.path().to_path_buf(),
            selected_harness: harness,
            harness_transport: HarnessTransport::Acp,
            gateway: Some(gateway(protocol)),
            ..Default::default()
        })
        .unwrap();

        assert!(
            !config
                .resolved_env_vars
                .values()
                .any(|value| { value.to_string_lossy().contains("private-test-key") }),
            "{harness} leaked the gateway key into the shell environment"
        );
        assert!(
            !config
                .resolved_env_vars
                .contains_key(&OsString::from("ANTHROPIC_BASE_URL"))
        );
        let codex_config = config
            .resolved_env_vars
            .get(&OsString::from("CODEX_CONFIG"));
        if harness == Harness::Codex {
            let value: serde_json::Value =
                serde_json::from_str(codex_config.unwrap().to_str().unwrap()).unwrap();
            assert_eq!(value, serde_json::json!({"model": "deployment"}));
        } else {
            assert!(codex_config.is_none());
        }
        assert_eq!(
            config.third_party_harness_model_config.unwrap().model_id,
            "deployment"
        );
        assert_eq!(config.gateway.unwrap().api_key(), "private-test-key");
    }
}

fn config(harness: Harness, gateway: &ResolvedGateway) -> Result<GatewayLaunchConfig> {
    let HarnessKind::ThirdParty(harness) = harness_kind(harness, HarnessTransport::Acp)? else {
        bail!("unsupported")
    };
    Ok(harness.gateway_config(gateway)?)
}

#[test]
fn incompatible_gateway_fails_instead_of_using_default_provider() {
    let gateway = gateway(GatewayProtocol::AnthropicMessages);
    assert!(config(Harness::Codex, &gateway).is_err());
    let HarnessKind::ThirdParty(codex) =
        harness_kind(Harness::Codex, HarnessTransport::Pty).unwrap()
    else {
        panic!("expected Codex")
    };
    assert!(codex.gateway_config(&gateway).is_err());
}

#[test]
fn claude_messages_route_uses_api_root_and_pins_selected_model() {
    let mut gateway = gateway(GatewayProtocol::AnthropicMessages);
    gateway.base_url = "https://gateway.example/proxy/v1/messages/".into();
    let HarnessKind::ThirdParty(claude) =
        harness_kind(Harness::Claude, HarnessTransport::Pty).unwrap()
    else {
        panic!("expected Claude")
    };
    let settings = claude.gateway_config(&gateway).unwrap();
    assert_eq!(
        settings.env[&OsString::from("ANTHROPIC_BASE_URL")],
        "https://gateway.example/proxy"
    );
    assert_eq!(
        settings.env[&OsString::from("ANTHROPIC_API_KEY")],
        "private-test-key"
    );
    assert_eq!(
        settings.env[&OsString::from("ANTHROPIC_DEFAULT_HAIKU_MODEL")],
        "deployment"
    );
    assert_eq!(settings.env[&OsString::from("CLAUDE_CODE_OAUTH_TOKEN")], "");
    assert_eq!(settings.model, "deployment");
}

#[test]
fn gateway_validation_rejects_wrong_reference_and_unsafe_url() {
    let mut gateway = gateway(GatewayProtocol::OpenAiResponses);
    assert!(gateway.validate(uuid::Uuid::new_v4()).is_err());
    gateway.base_url = "https://user:password@gateway.example/v1".into();
    assert!(gateway.validate(gateway.config_id).is_err());
}

#[test]
fn typed_gateway_overrides_worker_endpoint_without_becoming_a_task_secret() {
    use warp_managed_secrets::ManagedSecretValue;

    use crate::ai::agent_sdk::driver::{AgentDriverOptions, split_run_options};
    let root = tempfile::tempdir().unwrap();
    let gateway = gateway(GatewayProtocol::AnthropicMessages);
    let gateway_id = gateway.config_id;
    let options = AgentDriverOptions {
        working_dir: root.path().to_path_buf(),
        selected_harness: Harness::Claude,
        gateway: Some(gateway),
        secrets: HashMap::from([(
            "ORDINARY_SECRET".into(),
            ManagedSecretValue::raw_value("ordinary"),
        )]),
        environment_variables: HashMap::from([("ANTHROPIC_API_KEY".into(), "worker-key".into())]),
        ..Default::default()
    };
    let (_, config) = split_run_options(options).unwrap();
    assert_eq!(config.gateway.unwrap().config_id, gateway_id);
    assert_eq!(config.secrets.len(), 1);
    assert!(config.secrets.contains_key("ORDINARY_SECRET"));
    assert_eq!(
        config.resolved_env_vars[&OsString::from("ANTHROPIC_API_KEY")],
        "private-test-key"
    );
}

#[test]
fn legacy_launch_keeps_model_credentials_and_auth_preflight() {
    use crate::ai::agent_sdk::driver::{AgentDriverOptions, split_run_options};
    use crate::ai::ambient_agents::task::HarnessModelConfig;
    let root = tempfile::tempdir().unwrap();
    let (_, config) = split_run_options(AgentDriverOptions {
        working_dir: root.path().to_path_buf(),
        selected_harness: Harness::Claude,
        third_party_harness_model_config: Some(HarnessModelConfig {
            model_id: "legacy-model".into(),
            reasoning_level: None,
        }),
        environment_variables: HashMap::from([("ANTHROPIC_API_KEY".into(), "worker-key".into())]),
        ..Default::default()
    })
    .unwrap();
    assert_eq!(
        config.third_party_harness_model_config.unwrap().model_id,
        "legacy-model"
    );
    assert_eq!(
        config.resolved_env_vars[&OsString::from("ANTHROPIC_API_KEY")],
        "worker-key"
    );
    assert!(config.gateway.is_none());
}
