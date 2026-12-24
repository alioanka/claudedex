# security/encryption.py

import os
import logging
import hashlib
import secrets
from typing import Dict, Any, Union, List
from datetime import datetime
from cryptography.fernet import Fernet
import base64
import json

logger = logging.getLogger(__name__)

class EncryptionManager:
    """Secure encryption for sensitive data"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self._master_key = self._get_or_create_master_key()
        self._fernet = Fernet(self._master_key)
        
    def _get_or_create_master_key(self) -> bytes:
        """Get or create master encryption key"""
        # 1. First, check if encryption_key is provided directly in config (from .env)
        if 'encryption_key' in self.config:
            encryption_key = self.config['encryption_key']
            if isinstance(encryption_key, str):
                # If it's a string, it should be a base64-encoded Fernet key
                try:
                    # Validate it's a proper Fernet key
                    key_bytes = encryption_key.encode() if isinstance(encryption_key, str) else encryption_key
                    Fernet(key_bytes)  # This will raise if invalid
                    logger.info("Using encryption key from config/environment")
                    return key_bytes
                except Exception as e:
                    logger.warning(f"Invalid encryption_key in config: {e}. Falling back to file-based key.")

        # 2. Fall back to file-based key
        key_file = self.config.get('key_file', '.encryption_key')

        if os.path.exists(key_file):
            with open(key_file, 'rb') as f:
                logger.info(f"Using encryption key from file: {key_file}")
                return f.read()
        else:
            # Generate new key
            key = Fernet.generate_key()

            # O_EXCL: two modules starting together must not end up with
            # different keys, and the file is never world-readable.
            try:
                fd = os.open(key_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            except FileExistsError:
                with open(key_file, 'rb') as f:
                    return f.read()
            with os.fdopen(fd, 'wb') as f:
                f.write(key)

            logger.info("New encryption key generated and saved to file")
            return key
            
    def encrypt_sensitive_data(self, data: Union[str, Dict, List]) -> str:
        """Encrypt sensitive data"""
        try:
            # Convert to JSON if needed
            if isinstance(data, (dict, list)):
                data = json.dumps(data)
            elif not isinstance(data, str):
                data = str(data)
                
            # Encrypt
            encrypted = self._fernet.encrypt(data.encode())
            
            # Return base64 encoded string
            return base64.b64encode(encrypted).decode()
            
        except Exception as e:
            logger.error(f"Encryption failed: {e}")
            raise
            
    def decrypt_sensitive_data(self, encrypted_data: str) -> Union[str, Dict, List]:
        """Decrypt sensitive data"""
        try:
            # Decode from base64
            encrypted = base64.b64decode(encrypted_data.encode())

            # Decrypt
            decrypted = self._fernet.decrypt(encrypted).decode()

            # Try to parse as JSON
            try:
                return json.loads(decrypted)
            except json.JSONDecodeError:
                return decrypted

        except Exception as e:
            logger.error(f"Decryption failed: {type(e).__name__}: {e}")
            logger.error("This usually means the ENCRYPTION_KEY has changed since the data was encrypted.")
            logger.error("Solution: run 'python scripts/force_reimport_credentials.py' to re-encrypt with the current key")
            raise
            
    def encrypt_api_key(self, api_key: str) -> Dict[str, str]:
        """Encrypt API key with metadata"""
        encrypted = self.encrypt_sensitive_data(api_key)
        
        return {
            'encrypted_key': encrypted,
            'key_id': self._generate_key_id(api_key),
            'encrypted_at': datetime.utcnow().isoformat(),
            'algorithm': 'Fernet'
        }
        
    def decrypt_api_key(self, encrypted_data: Dict[str, str]) -> str:
        """Decrypt API key from metadata"""
        return self.decrypt_sensitive_data(encrypted_data['encrypted_key'])
        
    def encrypt_wallet_key(self, private_key: str) -> Dict[str, str]:
        """Encrypt wallet private key with extra security"""
        # Add extra entropy
        salt = secrets.token_hex(16)
        salted_key = f"{salt}:{private_key}"
        
        encrypted = self.encrypt_sensitive_data(salted_key)
        
        return {
            'encrypted_key': encrypted,
            'key_id': self._generate_key_id(private_key),
            'encrypted_at': datetime.utcnow().isoformat(),
            'algorithm': 'Fernet+Salt'
        }
        
    def decrypt_wallet_key(self, encrypted_data: Dict[str, str]) -> str:
        """Decrypt wallet private key"""
        decrypted = self.decrypt_sensitive_data(encrypted_data['encrypted_key'])
        
        # Remove salt
        if ':' in decrypted:
            _, private_key = decrypted.split(':', 1)
            return private_key
        return decrypted
        
    def _generate_key_id(self, key: str) -> str:
        """Generate unique ID for key (for tracking without exposing)"""
        return hashlib.sha256(key.encode()).hexdigest()[:16]
        
    def generate_key(self) -> str:
        """
        Generate a new encryption key
        """
        return Fernet.generate_key().decode()

