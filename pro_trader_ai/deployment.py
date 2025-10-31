# deployment.py - DEPLOYMENT AND CI/CD SCRIPTS
import logging
import subprocess
import yaml
import json
from datetime import datetime
from typing import Dict, List, Optional
from pathlib import Path


logger = logging.getLogger(__name__)


class DeploymentManager:
    """Manage deployment of the trading system"""

    def __init__(self, config_path: str = "deployment_config.yaml"):
        self.config_path = config_path
        self.config = self.load_config()

    def load_config(self) -> Dict:
        """Load deployment configuration"""
        try:
            with open(self.config_path, 'r') as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            logger.warning(f"Deployment config not found at {self.config_path}")
            return {}

    def deploy_environment(self, environment: str, version: str) -> bool:
        """Deploy to a specific environment"""
        if environment not in self.config.get('environments', {}):
            logger.error(f"Environment {environment} not found in config")
            return False

        env_config = self.config['environments'][environment]

        try:
            # Run deployment steps
            for step in env_config.get('deployment_steps', []):
                self._run_deployment_step(step, environment, version)

            logger.info(f"Successfully deployed version {version} to {environment}")
            return True

        except Exception as e:
            logger.error(f"Deployment to {environment} failed: {e}")
            return False

    def _run_deployment_step(self, step: Dict, environment: str, version: str):
        """Run a single deployment step"""
        step_type = step.get('type')

        if step_type == 'command':
            command = step['command'].format(
                environment=environment,
                version=version,
                **self.config.get('variables', {})
            )
            self._run_command(command)

        elif step_type == 'copy_files':
            source = step['source'].format(
                environment=environment,
                version=version,
                **self.config.get('variables', {})
            )
            destination = step['destination'].format(
                environment=environment,
                version=version,
                **self.config.get('variables', {})
            )
            self._copy_files(source, destination)

        elif step_type == 'docker_build':
            self._build_docker_image(step, environment, version)

        elif step_type == 'kubernetes_deploy':
            self._deploy_kubernetes(step, environment, version)

    def _run_command(self, command: str):
        """Run a shell command"""
        logger.info(f"Running command: {command}")
        result = subprocess.run(command, shell=True, capture_output=True, text=True)

        if result.returncode != 0:
            raise Exception(f"Command failed: {result.stderr}")

        logger.info(f"Command output: {result.stdout}")

    def _copy_files(self, source: str, destination: str):
        """Copy files to deployment location"""
        logger.info(f"Copying from {source} to {destination}")
        # Implementation would use shutil or similar

    def _build_docker_image(self, step: Dict, environment: str, version: str):
        """Build Docker image"""
        dockerfile = step.get('dockerfile', 'Dockerfile')
        image_name = step['image_name'].format(version=version)

        command = f"docker build -t {image_name} -f {dockerfile} ."
        self._run_command(command)

    def _deploy_kubernetes(self, step: Dict, environment: str, version: str):
        """Deploy to Kubernetes"""
        config_file = step['config_file'].format(environment=environment)
        image_name = step['image_name'].format(version=version)

        # Update deployment with new image
        command = f"kubectl set image deployment/{step['deployment_name']} {step['container_name']}={image_name} -f {config_file}"
        self._run_command(command)

    def run_tests(self, test_type: str = "all") -> bool:
        """Run tests before deployment"""
        test_commands = {
            "unit": "python -m pytest tests/unit -v",
            "integration": "python -m pytest tests/integration -v",
            "all": "python -m pytest tests/ -v"
        }

        if test_type not in test_commands:
            logger.error(f"Unknown test type: {test_type}")
            return False

        try:
            self._run_command(test_commands[test_type])
            logger.info("All tests passed")
            return True
        except Exception as e:
            logger.error(f"Tests failed: {e}")
            return False

    def create_deployment_package(self, version: str) -> str:
        """Create deployment package"""
        package_dir = f"deployments/{version}"
        Path(package_dir).mkdir(parents=True, exist_ok=True)

        # Copy necessary files
        files_to_copy = [
            "requirements.txt",
            "Dockerfile",
            "src/",
            "config/",
            "models/",
            "scripts/"
        ]

        # Create version info
        version_info = {
            "version": version,
            "deployment_time": str(datetime.now()),
            "git_hash": self._get_git_hash()
        }

        with open(f"{package_dir}/version.json", 'w') as f:
            json.dump(version_info, f, indent=2)

        logger.info(f"Created deployment package for version {version}")
        return package_dir

    def _get_git_hash(self) -> str:
        """Get current git hash"""
        try:
            result = subprocess.run("git rev-parse --short HEAD", shell=True, capture_output=True, text=True)
            return result.stdout.strip()
        except Exception:
            return "unknown"